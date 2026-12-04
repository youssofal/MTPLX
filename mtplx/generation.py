"""Reference AR and native-MTP generation loops.

These loops intentionally favor correctness and observability over speed. The
optimized runtime can tighten the same contracts after the MTP-1 gates pass.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
import contextlib
import contextvars
import inspect
import json
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Literal

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .a3b_compiled_target_prefix import (
    ensure_a3b_whole_moe_request_preflight as _ensure_a3b_whole_moe_request_preflight,
    install_a3b_k1_target_prefix_route,
    validate_a3b_k1_device_draft_request,
    validate_a3b_k1_target_prefix_sampler,
)
from .a3b_whole_moe import validate_a3b_whole_moe_request
from .adaptive import AdaptiveDepthPolicy, ExpectedValueDepthPolicy
from .adaptive_dtemp import build_adaptive_dtemp_controller
from . import round_program as _round_program
from .attention_context import (
    attention_phase,
    current_attention_phase,
    exact_verify,
    model_forward_kind,
    row_stable_verify,
    row_stable_verify_enabled,
    row_stable_verify_required,
)
from .checkpoint_anchors import (
    AnchorPlan,
    CheckpointSink,
    checkpoint_coverage,
    configure_turn_markers,
    default_tail_backoff,
    retain_checkpoints,
    system_segment_end,
    turn_markers,
    user_turn_start,
)
from . import draft_replay
from .demotions import mark as _demotion_mark, note as _note_demotion, since as _demotions_since
from .deepseek_v4_adaptive_width import (
    validate_installed_deepseek_v4_adaptive_width_policy,
)
from .errors import is_allocation_failure
from .progress_heartbeat import tick as _owner_progress_tick
from .cache_state import (
    CacheSnapshot,
    detach_array_leaf,
    detach_cache_state,
    owned_recurrent_state_stats,
    restore_cache,
    rollback_after_verify,
    trim_verified_window_without_snapshot,
    snapshot_cache,
    snapshot_untrimmable_cache,
    snapshot_untrimmable_cache_lazy,
    tail_owned_attention_kv_stats,
    trim_verified_window_to_prefix,
)
from .qwen4_draft_k20_prescatter import (
    DraftK20PrescatterIneligible,
    claim_draft_route as _qwen4_draft_k20_prescatter_claim,
    greedy_chain_step as _qwen4_draft_k20_prescatter_greedy_step,
    is_enabled as _qwen4_draft_k20_prescatter_enabled,
    read_draft as _qwen4_draft_k20_prescatter_read,
    release_draft_route as _qwen4_draft_k20_prescatter_release,
)
from .kernels.launch_cuts import capture_forward, counted_request, trace_forwards, traced_body
from . import compact_vocab_guard as _compact_vocab_guard
from . import draft_shortlist as _draft_shortlist
from . import draft_program as _draft_program
from . import qwen4_draft_device_chain as _qwen4_sampled_chain
from . import qwen4_draft_program as _qwen4_draft_program
from . import qwen4_mtp_advance as _qwen4_mtp_advance
from . import adaptive_ev_depth as _adaptive_ev_depth
from .qwen4_block_verify import (
    build_verifier as _qwen4_build_block_verifier,
    is_enabled as _qwen4_block_verify_enabled,
)
from .forkev_telemetry import ForkEVRecorder
from .fast_sampling import (
    MAX_DEVICE_TOP_K_ORDER,
    BatchedSparseDistributions,
    apply_penalties_mlx,
    batched_sparse_distributions_from_mlx_logits,
    device_sample_key,
    sample_token_ids_from_mlx_logits,
    selected_read_report,
    step_read_report,
    sparse_distribution_from_mlx_logits,
    sparse_distribution_from_mlx_logits_relaxed_ties,
    sparse_distribution_rows_from_mlx_logits,
    sparse_distributions_from_mlx_logits,
)
from .gdn_capture import resolve_gdn_capture_backend
from .graphbank import (
    CompiledVerifyBank,
    FixedM4CapacityPlan,
    FixedM4GrowthRefused,
    SpecDecodeGraphBank,
    TensorOffsetQSACache,
    _float32_gdn_key_scale_head_dim,
    _float32_gdn_key_scale_why,
    cache_array_tree,
    compiled_verify_mode,
    ensure_eager_window_capacity,
    fixed_m4_copy_windows_enabled,
    fixed_m4_lane_retired_reason as _fixed_m4_lane_retired_reason,
    paged_offsets_context_ok as _paged_offsets_context_ok,
    promote_kv_cache_offsets,
    set_paged_offsets_context_ok,
    stamp_rope_delta,
    verify_max_width,
)
from .native_mlp import set_native_mlp_context
from .prefill_rungs import draft_history_scope
from .one_copy import (
    hand_back_on_raise,
    held_qsa_rows,
    layers_to_resize,
    lease_return as one_copy_lease_return,
    note_anchor as one_copy_note_anchor,
    one_copy_runtime,
    one_copy_store,
    prefill_rows_scope,
    prefill_rows_target,
    prompt_lease_fields,
    qsa_buffers_short,
    qsa_entries,
    resize_bill,
    resize_qsa_buffers,
)
from .mtp_history_cache_only import (
    mtp_history_cache_arrays,
    mtp_history_cache_only_enabled,
)
from .loop_guard import LoopGuard, loop_guard_config_from_env
from .thinking_guard import ThinkingGuard, ThinkingGuardConfig
from .profiles import resolve_long_context_mtp_depth
from .qsa_mtp_precompute import (
    precompute_and_stage_qsa_replay_caches,
    precompute_mtp_indexer_replay,
    qsa_mtp_outer_device_core_supported,
    qsa_mtp_precompute_enabled,
)
from .runtime import MTPLXRuntime
from .sampling import (
    non_finite_logits_error,
    SamplerConfig,
    SparseDistribution,
    client_controls,
    min_p_filter,
    acceptance_probability as compute_acceptance_probability,
    distribution_from_logits as dense_distribution_from_logits,
    residual_distribution,
    sample_from_distribution,
)
from .session_bank import _boundary_true_restore_enabled
from .token_ids import as_token_tuple
from .runtime_options import (
    block_prefix_restore_enabled,
    env_bool,
    qwen4_opdiet_enabled,
)
from .route_tape import RouteTape, counter_deltas

Mode = Literal["ar", "mtp1", "mtpk", "mtpa"]
VerifyStrategy = Literal[
    "batched",
    "sequential",
    "capture",
    "capture_commit",
    "graphbank",
    "graphbank_capture_commit",
    "target_prefix",
    "trim_commit",
]

_PREFILL_CHUNK_SIZE_OVERRIDE: ContextVar[int | None] = ContextVar(
    "mtplx_prefill_chunk_size_override",
    default=None,
)
_PREFILL_CHUNK_SIZE_OVERRIDE_EXPLICIT: ContextVar[bool] = ContextVar(
    "mtplx_prefill_chunk_size_override_explicit",
    default=True,
)

#: A request-local hook a server sets around one request's prompt read (``prefill_boundary_hook``): the cold reads
#: (``_prefill``, ``_prefill_with_hidden_sequence``) call it after each span, outside every forward, so other work
#: (another stream's decode round) can run between two spans. The spans are planned before the loop and the hook
#: never changes them, so the read's cache, logits and hidden are the same with it or without it. The reads that
#: report chunks through ``chunk_callback`` reach the same server code through that callback instead.
_PREFILL_BOUNDARY_HOOK: ContextVar[Callable[[], None] | None] = ContextVar(
    "mtplx_prefill_boundary_hook",
    default=None,
)


def reject_non_k1_a3b_whole_moe_request(rt: MTPLXRuntime, *, entrypoint: str) -> None:
    """Reject unsupported generation modes once, before they construct a prompt.

    generate_ar is supported: every one of its decode forwards is a single
    row, which the installed M1 route serves with per-row arithmetic that
    bit-matches the M2 verify route (enforced at install by the
    a3b_whole_moe_target_m1_m2_row_parity selfcheck lane).  Pure AR under
    whole-MoE is the ground-truth arm of the K1 AR-exactness gate.
    """

    if entrypoint == "generate_ar":
        return
    if bool(getattr(rt, "a3b_whole_moe_installed", False)):
        raise RuntimeError(
            f"installed A3B whole-MoE is owned by exact K1 generate_mtpk, not {entrypoint}"
        )


_CURRENT_PREFILL_CONTEXT_TOKENS: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "mtplx_current_prefill_context_tokens", default=None
)


def current_prefill_context_tokens(default: int = 0) -> int:
    """Context-local prefill prompt length (zero mutable ``os.environ`` writes; Astra H9).

    Checks (1) context-local ``_CURRENT_PREFILL_CONTEXT_TOKENS`` bound by
    ``generation.py``, (2) ``v3_scheduler.current_prefill_len()`` when running
    inside a V3 scheduler ``round_context_scope``, and (3) read-only fallback
    to ``MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS`` for legacy callers/tests.
    """
    local = _CURRENT_PREFILL_CONTEXT_TOKENS.get()
    if local is not None and int(local) > 0:
        return int(local)
    try:
        from .batching.v3_scheduler import current_prefill_len

        sched_len = int(current_prefill_len(0))
        if sched_len > 0:
            return sched_len
    except Exception:
        pass
    return _env_int("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS", default)


@contextlib.contextmanager
def _prefill_context_tokens_scope(prompt_tokens: int):
    """Bind ``_CURRENT_PREFILL_CONTEXT_TOKENS`` in context-local storage only."""
    tok = _CURRENT_PREFILL_CONTEXT_TOKENS.set(max(0, int(prompt_tokens)))
    try:
        yield
    finally:
        _CURRENT_PREFILL_CONTEXT_TOKENS.reset(tok)


def ensure_a3b_whole_moe_request_preflight(
    rt: MTPLXRuntime,
    prompt_ids: list[int],
    *,
    max_tokens: int,
    base_hidden_variant: str,
    prefill_layout: str | None = None,
) -> dict[str, Any]:
    """Prime the installed exact request geometry before prompt generation."""

    if not bool(getattr(rt, "a3b_whole_moe_installed", False)):
        return {"status": "disabled"}
    with _prefill_context_tokens_scope(len(prompt_ids)):
        layout = _sustained_prefill_layout() if prefill_layout is None else prefill_layout
        return _ensure_a3b_whole_moe_request_preflight(
            rt,
            rt.a3b_compiled_target_prefix_factory,
            prompt_tokens=len(prompt_ids),
            max_tokens=max_tokens,
            hidden_variant=base_hidden_variant,
            cache_factory=lambda: _make_target_prefill_cache(rt),
            prefill_layout=layout,
        )


def _resolve_runtime_mtp_hidden_variant(
    rt: MTPLXRuntime,
    requested: str | None,
) -> str:
    if requested in {None, "auto", "contract"}:
        return str(getattr(rt.contract, "hidden_variant", "post_norm") or "post_norm")
    return str(requested)


def _resolve_runtime_base_hidden_variant(
    rt: MTPLXRuntime,
    requested: str | None,
) -> str:
    if requested in {None, "auto", "contract"}:
        return str(getattr(rt.contract, "base_hidden_variant", "post_norm") or "post_norm")
    return str(requested)


def _resolve_runtime_mtp_position_mode(rt: MTPLXRuntime) -> str:
    raw = os.environ.get("MTPLX_MTP_POSITION_MODE")
    if raw is None:
        raw = getattr(rt.contract, "mtp_position_mode", "cache")
    normalized = str(raw or "cache").strip().lower().replace("-", "_")
    if normalized in {"", "0", "off", "false", "default", "cache", "local"}:
        return "cache"
    return normalized


def _eval_value_summary(value: Any) -> dict[str, Any]:
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return {
            "type": "array",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    if isinstance(value, dict):
        return {
            "type": "dict",
            "keys": [str(key) for key in value.keys()],
            "items": {
                str(key): _eval_value_summary(item) for key, item in value.items()
            },
        }
    if isinstance(value, (list, tuple)):
        return {
            "type": type(value).__name__,
            "items": [_eval_value_summary(item) for item in value],
        }
    return {"type": type(value).__name__}


def _eval(*values: Any, _caller_depth: int = 1) -> None:
    audit_path = os.environ.get("MTPLX_EVAL_AUDIT")
    if not audit_path:
        mx.eval(*values)
        # Every settled engine forward (prefill chunk, verify, AR step) proves
        # the model owner is alive; the stream stall watchdog compares readings.
        _owner_progress_tick()
        return

    try:
        caller = sys._getframe(_caller_depth)
    except ValueError:
        caller = None
    started = time.perf_counter()
    mx.eval(*values)
    _owner_progress_tick()
    elapsed_s = time.perf_counter() - started
    entry = {
        "elapsed_s": elapsed_s,
        "function": caller.f_code.co_name if caller is not None else None,
        "line": caller.f_lineno if caller is not None else None,
        "values": [_eval_value_summary(value) for value in values],
    }
    out = Path(audit_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
    if os.environ.get("MTPLX_EVAL_AUDIT_STDERR"):
        print(json.dumps(entry, sort_keys=True), file=sys.stderr)


def _env_enabled_default_on(name: str) -> bool:
    """Opt-out env read: unset resolves ON, "0"/"false"/"no"/"off" disables.

    The greedy-trio knobs (#313/#315c1/#318) moved to this resolution on the
    night-20260822 round-4 ruling (n=4 counterbalanced ABBA blend +2.7% mean,
    byte-identity held on greedy and sampled-seed lanes). Same falsy set as
    graphbank._batch_paged_offsets_enabled so the trio reads stay symmetric.
    """
    return str(os.environ.get(name, "1")).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _trio_max_context() -> int:
    """Prompt-token fence for the greedy-trio defaults (0 = no fence).

    Night-20260822 receipts: the trio stack blends +2.5..+9.8% on the
    0.5k-8k rungs but measured −2.9%/−2.7% at 16k/32k in the dedicated
    order-symmetric quad — so the defaults route by context, the same
    pattern as MTPLX_COMPILED_VERIFY_MAX_CONTEXT. Decided once per request
    from the prompt length (a request that grows past the fence mid-decode
    keeps its entry decision).
    """
    raw = os.environ.get("MTPLX_GREEDY_TRIO_MAX_CONTEXT", "12288").strip().lower()
    if raw in ("0", "off", "none", "unlimited"):
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 12288


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _env_falsey(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }


# MTPLX_QWEN4_DRAFT_K20_PRESCATTER -- read ONCE at import (in
# ``mtplx.qwen4_draft_k20_prescatter``), default OFF.  When off this constant
# is False, no plan is claimed, `_draft_k20_prescatter_plan` stays None, and
# the one draft-read site below is behind `is not None`, so the retained stock
# lane runs the code it ran before this module existed.
#
# When on (and the request is eligible -- the claim RAISES rather than falling
# back) each draft step builds its K20 support from the FR-Spec head's 65,536
# compact row instead of the 248,320 scattered one: no `put_along_axis`, a
# 65,536-lane `argpartition` and `logsumexp` instead of 248,320-lane ones, and
# the same `(ids, probs)` support because the ranked id table is strictly
# ascending.  See that module's docstring for the exactness argument.
_QWEN4_DRAFT_K20_PRESCATTER = _qwen4_draft_k20_prescatter_enabled()

# MTPLX_QWEN4_BLOCK_VERIFY -- read at import (in ``mtplx.qwen4_block_verify``)
# and re-copied by ``refresh_env_flags`` below once the server has stamped the
# model family's runtime env, default OFF.  When off this constant is False,
# no verifier is built, and the stock accept loop evaluates exactly the
# expressions it evaluated before -- same acceptance probability, same
# residual, same uniforms, same order.  When on, the loop runs block
# verification (Sun et al. 2024, arXiv:2403.10444) instead of the per-token
# Leviathan-Chen law: the reach budget is carried across depths instead of
# clipping each factor, water-filled across the depth d+1 draft support, and
# a rejection corrects from the deficit residual.  Both laws are exact
# samplers of the same target distribution (tests/test_block_verify_exact_law.py
# enumerates both); BV accepts deeper more often (+1.85% tokens/window
# measured offline on 381 real windows) and draws exactly the same number of
# uniforms.  See ``mtplx/qwen4_block_verify.py``.
_QWEN4_BLOCK_VERIFY = _qwen4_block_verify_enabled()


def refresh_env_flags() -> dict[str, bool]:
    """Re-copy the import-frozen gates from their owning modules.

    ``mtplx.runtime_options.refresh_env_flags`` re-reads the environment in
    the owning modules and then calls this, so the two constants above track
    the model family's runtime env the server stamped after this module was
    imported. Runs before any model load; never on the hot path.
    """

    global _QWEN4_DRAFT_K20_PRESCATTER, _QWEN4_BLOCK_VERIFY
    _QWEN4_DRAFT_K20_PRESCATTER = _qwen4_draft_k20_prescatter_enabled()
    _QWEN4_BLOCK_VERIFY = _qwen4_block_verify_enabled()
    return {
        "MTPLX_QWEN4_DRAFT_K20_PRESCATTER": bool(_QWEN4_DRAFT_K20_PRESCATTER),
        "MTPLX_QWEN4_BLOCK_VERIFY": bool(_QWEN4_BLOCK_VERIFY),
    }

def _family_capture_commit_enabled() -> bool:
    """qwen4_exp layer-owned capture-commit (``MTPLX_FAMILY_CAPTURE_COMMIT``).

    Commits a rejected verify window by replaying only the GDN recurrences
    from captured rows (+ trims for trimmable entries) instead of the
    rollback + trunk re-forward fallback (~27ms per rejected round measured
    2026-08-27). Default off while live receipts accumulate."""
    return env_bool("MTPLX_FAMILY_CAPTURE_COMMIT", default=False)


def _qwen4_fixed_m4_compiled_verify_requested(
    rt: Any,
    *,
    verify_strategy: str,
    compiled_mode: str,
    max_tokens: int,
    cached_tokens: int,
    prompt_tokens: int,
    speculative_depth: int = 3,
    session_bank: Any | None = None,
    prompt_ids: list[int] | None = None,
    receipt: dict | None = None,
    capacity_plan: FixedM4CapacityPlan | None = None,
    held_cache: Any | None = None,
) -> bool:
    """Construction gate for the shape-specialized physical-M4 verifier.

    ``prompt_ids`` is only ever handed to the session bank, as the entry the
    memory gate's reclaim must not evict: pass the ids the bank KEYS this
    prompt by (the surrogate view for an image request,
    ``vision.splice.vision_bank_key_ids``), not the model-input ids.

    On a runtime that has the lane, ``receipt`` is filled on every path.
    """

    del cached_tokens

    if not bool(getattr(rt, "qwen4_fixed_m4_compiled_verify", False)):
        return False
    if receipt is not None:
        receipt.update(requested_depth=int(speculative_depth), engaged=False)
    not_requested = (
        "verify_strategy_not_batched"
        if verify_strategy != "batched"
        else "compiled_verify_off"
        if compiled_mode == "off"
        else "no_decode_budget"
        if int(max_tokens) <= 0
        # The installed replay has no eager-authoritative double run; parity2
        # (compiled authoritative, every round compared) is its parity mode.
        else "compiled_verify_parity_mode"
        if compiled_mode == "parity"
        else None
    )
    if not_requested is not None:
        if receipt is not None:
            receipt["reason"] = not_requested
        return False
    head_k_dim = (
        None if compiled_mode == "parity2" else _float32_gdn_key_scale_head_dim(rt)
    )
    if head_k_dim is not None:
        # The same admission rule as CompiledVerifyBank's: a float32 stream
        # whose GDN key scale a fused kernel rewrites verifies eagerly, here
        # by not installing the lane (an installed lane may not fall back).
        # parity2, the lane's own instrument, still installs to measure it.
        if receipt is not None:
            receipt["reason"] = "float32_gdn_key_scale"
        _note_demotion("fixed_m4_lane_skipped", _float32_gdn_key_scale_why(head_k_dim))
        return False
    _retired = _fixed_m4_lane_retired_reason()
    if _retired is not None:
        # A kernel this GPU refused retired the lane for the process
        # (graphbank first-dispatch guard): plain eager batched verify.
        if receipt is not None:
            receipt["reason"] = "dispatch_retired"
        _note_demotion("fixed_m4_lane_skipped", _FIXED_M4_RETIRED_SKIP_REASON)
        return False
    # A draft depth of 1 or 2 is admitted like depth 3: its verify rounds of
    # two and three rows replay the lane's step at their width
    # (graphbank ``replay_fixed_m4_narrow``).
    fits = _qwen4_fixed_m4_lane_fits(
        rt, prompt_tokens=int(prompt_tokens), session_bank=session_bank,
        prompt_ids=prompt_ids, receipt=receipt,
        capacity_plan=capacity_plan or FixedM4CapacityPlan.for_request(max_tokens, runtime=rt),
        held_cache=held_cache,
    )
    if receipt is not None:
        receipt.update(engaged=fits, reason="admitted" if fits else "memory_gate")
    return fits


# Why an image request is kept off the compiled verify lane, by the reason the
# request record carries. One constant line each: the demotion ledger formats
# nothing.
_VISION_COMPILED_VERIFY_REFUSALS: dict[str, str] = {
    "vision_dense_kill_switch": (
        "MTPLX_DENSE_VISION_COMPILED_VERIFY=0: dense image requests keep the eager "
        "verifier; Flash-Next image requests are not affected"
    ),
    "vision_kill_switch": (
        "MTPLX_QWEN4_VISION_COMPILED_VERIFY=0: image requests keep the eager "
        "verifier, as they did before the compiled image route"
    ),
    "vision_dense_mrope": (
        "a dense-path image request at the Flash-Next fixed-M4 door: that "
        "lane is the QSA family's; the dense families take the compiled "
        "verify bank through their own admission "
        "(_dense_vision_compiled_verify_admission)"
    ),
    "vision_qsa_disabled": (
        "MTPLX_QWEN4_VISION_QSA=0 is a diagnostic only the eager verifier "
        "serves (it reads the request context, which the compiled verify lane "
        "never does), so this image request keeps the eager verifier"
    ),
    "vision_state_rebase": (
        "MTPLX_STATE_REBASE_EVERY replaces the cache under an installed verify "
        "bank, so this image request keeps the eager verifier"
    ),
    "vision_table_length_mismatch": (
        "the image position table does not cover the prompt row for row, so "
        "this image request keeps the eager verifier"
    ),
    "vision_tail_block_in_image": (
        "the prompt ends less than one indexer block after an image: the "
        "first block completed in decode starts on an image row, whose "
        "position is not the sequence index plus the image delta, so this "
        "request keeps the eager verifier (chat templates never produce this "
        "shape; a raw prompt can)"
    ),
}


_VISION_GENERIC_BANK_EAGER_REASON = (
    "only the fixed-M4 verify lane hands its cache bank the image position "
    "delta; this image request's verify strategy would have used another "
    "compiled route, so it keeps the eager verifier"
)


_DENSE_OLDER_FP16_LONG_REASON = (
    "a dense request that starts at a 64K view with an FP16 pack on a Mac without "
    "tensor units verifies on the shipped eager route; the compiled verifier measured "
    "slower in that cell (9B restored greedy 60.97 against 53.69 tok/s, 20 Nov)"
)


def _dense_older_fp16_long(rt: Any, cache: Any, prompt_len: int) -> bool:
    """True when this dense-trunk request starts in the measured older-family FP16 cell
    (``dense_causal_attention.older_fp16_long``): its first verify reads 64K rows or more.

    Such a request keeps the shipped route end to end: no compiled verify bank, so its
    caches stay the stock ones and every round verifies eager, as the parent does.
    Naming ``dense_causal_attention`` in the launch-cut switch measures the native path
    there again. A request that grows past 64K keeps its bank until the call that reaches
    64K, which hands it to the same route (``CompiledVerifyBank._fallback_reason``)."""
    from .kernels import dense_causal_attention, launch_cuts

    if not getattr(rt, "dense_verify_default", False) or prompt_len + 1 < dense_causal_attention.LONG_ROWS:
        return False
    args = getattr(getattr(rt.model, "language_model", rt.model), "args", None)
    # The first full-attention bank's keys: [batch, KV heads, rows, dims] (a quantized
    # bank's tuple has no single dtype and is not this cell).
    keys = None
    for entry in cache or ():
        keys = getattr(entry, "keys", None)
        if len(getattr(keys, "shape", ())) == 4:
            break
        keys = None
    if args is None or keys is None:
        return False
    _, kv_heads, _, dim = keys.shape
    return dense_causal_attention.older_fp16_long(
        int(getattr(args, "num_attention_heads", 0) or 0), int(kv_heads), int(dim), keys.dtype, prompt_len + 1,
    ) and not launch_cuts.named(dense_causal_attention.CUT)


def _vision_rope_request(vision_splice: Any | None) -> bool:
    """True when this request's forwards rope through the request context.

    The exact condition under which ``_vision_rope_scope_for`` opens a
    ``vision_rope`` scope, decided by the same predicate the session bank key
    is salted on (``mtplx.vision.splice.mrope_rope_state``): an image request
    of a family with an M-RoPE contract (qwen4_exp) whose table was built.
    Such a request may only reach a fixed-capacity QSA bank through the
    admission below, which hands the bank the delta; every other compiled
    route stays off it.
    """

    if vision_splice is None or _dense_mrope_state_of(vision_splice) is not None:
        return False
    from mtplx.vision.splice import mrope_rope_state

    # The one predicate the scope and the session bank key are decided on.
    return mrope_rope_state(vision_splice) is not None


def _qwen4_indexer_compress_ratio(rt: Any) -> int:
    """Tokens per pooled indexer block of the served model (0 when unreadable)."""

    model = getattr(rt, "model", None)
    text = getattr(model, "language_model", model)
    args = getattr(text, "args", None)
    if args is None:
        args = getattr(getattr(text, "model", None), "args", None)
    return max(0, int(getattr(args, "indexer_compress_ratio", 0) or 0))


def _vision_image_count(vision_splice: Any, prompt_ids: Sequence[int]) -> int:
    for name in ("pad_counts", "image_grids", "image_digests"):
        value = getattr(vision_splice, name, None)
        if value:
            return len(value)
    pad_id = int(vision_splice.image_pad_token_id)
    return sum(
        1
        for index, token in enumerate(prompt_ids)
        if token == pad_id and (index == 0 or prompt_ids[index - 1] != pad_id)
    )


def _qwen4_vision_compiled_verify_admission(
    rt: Any, vision_splice: Any | None, prompt_ids: Sequence[int]
) -> dict[str, object]:
    """Can the compiled verify lane carry this request's rotary positions?

    Returns ``positions`` (``text`` | ``vision_sequential`` | ``vision_delta``),
    ``rope_delta`` (the int the verify bank must own, or None for the text
    trace), ``images`` and ``refusal`` (a key of
    ``_VISION_COMPILED_VERIFY_REFUSALS``, or None).

    Past the last image every position of the request's table is the sequence
    index plus one delta on all three axes, so a fixed bank that rotates at
    ``offset + delta`` is the eager route bit for bit. One shape breaks that:
    a pooled indexer key rotates at its block's FIRST token, and the first
    block completed in decode starts at ``(len(prompt) // ratio) * ratio``,
    inside the prompt. If that row is an image row its position is a grid
    position, not index plus delta, so the request stays eager.
    """

    if vision_splice is None:
        return {"positions": "text", "rope_delta": None, "images": 0, "refusal": None}
    images = _vision_image_count(vision_splice, prompt_ids)

    def verdict(positions: str, rope_delta: int | None, refusal: str | None):
        return {
            "positions": positions,
            "rope_delta": rope_delta,
            "images": images,
            "refusal": refusal,
        }

    from mtplx.vision.splice import mrope_rope_state

    # (table, delta) exactly when the request's forwards rope through the
    # request scope: the predicate the scope and the bank key are decided on.
    roped = mrope_rope_state(vision_splice)
    table = roped[0] if roped is not None else None
    delta = roped[1] if roped is not None else 0
    dense = _dense_mrope_state_of(vision_splice) is not None
    positions = "vision_delta" if dense or roped is not None else "vision_sequential"
    carried = delta if roped is not None and not dense else None
    if not env_bool("MTPLX_QWEN4_VISION_COMPILED_VERIFY", default=True):
        # The kill switch is the previous behaviour: no image request at all.
        return verdict(positions, carried, "vision_kill_switch")
    if dense:
        return verdict(positions, None, "vision_dense_mrope")
    if _env_int("MTPLX_STATE_REBASE_EVERY", 0) > 0:
        # Rebasing replaces the cache even when the image uses sequential
        # positions, leaving an installed verifier bound to the old entries.
        return verdict(positions, carried, "vision_state_rebase")
    if positions == "vision_sequential":
        # No table and no delta: the request was prefilled at plain sequence
        # positions and decodes at them. That is the text trace.
        return verdict(positions, None, None)
    from mtplx.models.qwen4_exp import vision_qsa_enabled

    if not vision_qsa_enabled():
        return verdict(positions, carried, "vision_qsa_disabled")
    if table is not None:
        if int(table.shape[1]) != len(prompt_ids):
            return verdict(positions, carried, "vision_table_length_mismatch")
        ratio = _qwen4_indexer_compress_ratio(rt)
        pad_id = int(vision_splice.image_pad_token_id)
        last_pad = next(
            (
                index
                for index in range(len(prompt_ids) - 1, -1, -1)
                if prompt_ids[index] == pad_id
            ),
            -1,
        )
        if ratio <= 0 or last_pad >= (len(prompt_ids) // ratio) * ratio:
            return verdict(positions, carried, "vision_tail_block_in_image")
    return verdict(positions, carried, None)


def _qwen4_fixed_m4_admission(
    rt: Any,
    *,
    vision_splice: Any | None,
    prompt_ids: Sequence[int],
    bank_key_ids: Sequence[int],
    verify_strategy: str,
    compiled_mode: str,
    max_tokens: int,
    cached_tokens: int,
    speculative_depth: int,
    session_bank: Any | None,
    receipt: dict,
    capacity_plan: FixedM4CapacityPlan | None = None,
    held_cache: Any | None = None,
) -> tuple[bool, int | None]:
    """Admit one request to the compiled fixed-M4 verify lane.

    Returns ``(admitted, rope_delta)``. ``rope_delta`` is the rotary delta the
    verify bank must own for an image request and None for the text trace
    (text requests, and image requests at plain sequence positions).

    The position check runs first: it is host arithmetic, while the memory
    gate behind it may evict idle bank entries, which a request that stays
    eager anyway should not cost. A runtime without the lane records nothing.
    """

    if not bool(getattr(rt, "qwen4_fixed_m4_compiled_verify", False)):
        return False, None
    vision = _qwen4_vision_compiled_verify_admission(rt, vision_splice, prompt_ids)
    receipt.update(
        positions=vision["positions"],
        rope_delta=vision["rope_delta"],
        images=vision["images"],
    )
    refusal = vision["refusal"]
    if refusal is not None:
        receipt.update(
            requested_depth=int(speculative_depth), engaged=False, reason=refusal
        )
        _note_demotion(
            "vision_request_eager_verify", _VISION_COMPILED_VERIFY_REFUSALS[refusal]
        )
        return False, None
    admitted = _qwen4_fixed_m4_compiled_verify_requested(
        rt,
        verify_strategy=verify_strategy,
        compiled_mode=compiled_mode,
        max_tokens=max_tokens,
        cached_tokens=cached_tokens,
        prompt_tokens=len(prompt_ids),
        speculative_depth=speculative_depth,
        session_bank=session_bank,
        # The session's own entry is keyed by these ids; an image entry is
        # keyed by surrogates, so the model-input ids would protect nothing.
        prompt_ids=list(bank_key_ids),
        receipt=receipt,
        capacity_plan=capacity_plan,
        held_cache=held_cache,
    )
    return admitted, (vision["rope_delta"] if admitted else None)


# The prefill admission line (server _PREFILL_ADMISSION_PRESSURE_FRACTION).
_QWEN4_FIXED_M4_PRESSURE_FRACTION = 0.97


def _qwen4_text_args(rt: Any) -> Any:
    """The served QSA model's text args, or None when the runtime has none."""

    model = getattr(rt, "model", None)
    text = getattr(model, "language_model", model)
    args = getattr(text, "args", None)
    if args is None:
        args = getattr(getattr(text, "model", None), "args", None)
    return args


def _qwen4_fixed_m4_promotion_bytes_per_token(rt: Any) -> int:
    """Bytes the fixed-M4 promotion re-materializes per context token.

    graphbank.from_qsa_cache pads every QSA layer's keys, values, raw
    indexer keys and pooled keys into fixed banks: per layer
    2 x kv_heads x head_dim x bf16 + idx_dim x bf16 + idx_dim x bf16 / ratio
    (28,416 on the Flash-Next geometry: 12 x (2,048 + 256 + 64)). 0 when
    the served model does not expose that geometry.
    """

    args = _qwen4_text_args(rt)
    layer_types = list(getattr(args, "layer_types", None) or ())
    n_qsa = sum(1 for kind in layer_types if kind != "linear_attention")
    kv_heads = int(getattr(args, "num_key_value_heads", 0) or 0)
    head_dim = int(getattr(args, "head_dim", 0) or 0)
    idx_dim = int(getattr(args, "indexer_head_dim", 0) or 128)
    ratio = max(1, int(getattr(args, "indexer_compress_ratio", 0) or 4))
    if n_qsa <= 0 or kv_heads <= 0 or head_dim <= 0:
        return 0
    return n_qsa * (2 * kv_heads * head_dim * 2 + idx_dim * 2 + (idx_dim * 2) // ratio)


def _qwen4_fixed_m4_bank_rows(
    rt: Any, prompt_tokens: int, capacity_plan: FixedM4CapacityPlan | None = None,
) -> int:
    """Rows per QSA layer the fixed-M4 promotion allocates for this prompt.

    The prompt plus the initial growth reserve, rounded the way
    graphbank.TensorOffsetQSACache.from_qsa_cache rounds it: to the QSA ratio
    on the dense lane; on the rows-gather lane (MTPLX_QSA_GATHER at
    MTPLX_QSA_GATHER_MIN_CONTEXT tokens or more) to the K/V step and then up
    to the capacity bucket, at most 7,936 rows more than the step alone.
    """

    prompt_tokens = max(0, int(prompt_tokens))
    args = _qwen4_text_args(rt)
    ratio = max(1, int(getattr(args, "indexer_compress_ratio", 0) or 4))
    plan = capacity_plan or FixedM4CapacityPlan.for_request(None, runtime=rt)
    return plan.rows(prompt_tokens, ratio, TensorOffsetQSACache.step)


def _qwen4_fixed_m4_adoption_rows(
    rt: Any, prompt_tokens: int, plan: FixedM4CapacityPlan, bank_rows: int,
    held_rows: int,
) -> int | None:
    """The rows the promotion adopts the stock buffers at, or None if it copies.

    The same rule the bank applies when it is built
    (``TensorOffsetQSACache.adoptable_rows``), on this request's plan. It
    reads the keys, values and raw index keys; the pooled index keys are the
    caller's to check (``one_copy.qsa_buffers_short``).
    """

    from .models.qwen4_exp import _qsa_gather_enabled, _qsa_gather_min_context

    args = _qwen4_text_args(rt)
    ratio = max(1, int(getattr(args, "indexer_compress_ratio", 0) or 4))
    rows_gather = _qsa_gather_enabled() and int(prompt_tokens) >= _qsa_gather_min_context()
    return TensorOffsetQSACache.adoptable_capacity(
        held_rows, bank_rows, ratio=ratio, kv_step=TensorOffsetQSACache.step,
        rows_gather=rows_gather, bucket=int(plan.bucket or 0),
    )


def _qwen4_fixed_m4_promotion_bill(
    rt: Any, prompt_tokens: int, plan: FixedM4CapacityPlan, bank_rows: int,
    held_cache: Any | None, held_rows: int | None, per_token: int,
) -> tuple[str, int, int]:
    """How the fixed-M4 bank gets its rows: (how, bytes it takes, rows it holds).

    - ("adopted", 0, rows): the one-copy store's buffers (``held_cache``)
      hold every row and pooled block the bank needs, and it takes them as
      they are. Nothing is allocated.
    - ("resized", peak, rows): buffers at other rows are resized one layer
      at a time before the bank adopts them (one_copy.resize_bill), and the
      bank holds what a padded copy would, at the same rows. Pooled index
      keys a short suffix left short of the bank's blocks, beside keys,
      values and raw index keys the bank adopts, are resized on either lane
      (2026-10-01 review: the bank used to grow them as it was built,
      unbilled). Whole layers are resized on the rows-gather lane: the
      2026-10-01 Pi turn of 147,396 tokens fit its 147,456 held rows but not
      the 1,024-row reserve, the padded copy of its 148,480-row bank was
      priced at 4.22 GB and refused, and that turn and the 39 after it
      verified eagerly; resizing to the same rows is 0.38 GB. The dense lane
      keeps its copy there: its prefill does not size the buffers for the
      bank, so every short turn would resize, and its banks are small.
    - ("copied", the whole padded bank, bank_rows): every other case, as
      before.
    """

    if held_cache is not None:
        rows = (
            _qwen4_fixed_m4_adoption_rows(rt, prompt_tokens, plan, bank_rows, held_rows)
            if held_rows is not None else None
        )
        if rows is not None:
            if not qsa_buffers_short(held_cache, rows):
                return "adopted", 0, rows
            peak = resize_bill(held_cache, rows)
            if peak is not None:
                return "resized", peak, rows
        from .models.qwen4_exp import _qsa_gather_enabled, _qsa_gather_min_context

        if _qsa_gather_enabled() and int(prompt_tokens) >= _qsa_gather_min_context():
            peak = resize_bill(held_cache, bank_rows)
            if peak is not None:
                return "resized", peak, int(bank_rows)
    return "copied", int(bank_rows) * per_token, int(bank_rows)


def _qwen4_qsa_layer_count(rt: Any) -> int:
    """QSA (full-attention) layers of the served Flash-Next geometry, or 0."""

    args = _qwen4_text_args(rt)
    return sum(
        1 for kind in (getattr(args, "layer_types", None) or ())
        if kind != "linear_attention"
    )


def _qwen4_fixed_m4_layer_fits(
    rt: Any, need: int, *, session_bank: Any | None = None,
    protect_ids: Sequence[int] | None = None,
) -> bool:
    """Room under the lane's line for ``need`` more bytes of the QSA layers.

    What a layer-at-a-time change of the conversation's buffers asks: an
    installed bank's growth, for its bill before any leaf changes and then
    for each layer's new banks (graphbank ``reserve_fixed_m4_window``,
    through ``FixedM4CapacityPlan.admit_growth``), and the resize of the
    held buffers before the bank adopts them, for each layer
    (``_qwen4_fixed_m4_resize_held``). The allocator's cached bytes are
    released first (they include the old layers a resize or a growth
    already let go of), then idle session-bank entries give way: the
    running conversation is held by this request, not by the bank, and its
    own prompt entry is protected. The request's answer was admitted with
    its whole budget, so a refusal during the answer means something
    outside the engine took the memory.
    """

    limit = _metal_memory_limit_bytes(rt)
    if limit <= 0:
        return True
    need = int(need)
    line = int(limit * _QWEN4_FIXED_M4_PRESSURE_FRACTION)
    if _mlx_live_memory_bytes() + need <= line:
        return True
    _mlx_release_allocator_cache()
    live = _mlx_live_memory_bytes()
    if live + need <= line:
        return True
    reclaim = getattr(session_bank, "shrink_for_admission", None)
    if callable(reclaim):
        bank_before = int(getattr(session_bank, "total_nbytes", 0) or 0)
        reclaim(
            max(0, bank_before - max(0, live + need - line)),
            protect_tokens=list(protect_ids or ()),
            reason="fixed_m4_growth",
        )
        _mlx_release_allocator_cache()
        if _mlx_live_memory_bytes() + need <= line:
            return True
    return False


def _qwen4_fixed_m4_resize_held(
    rt: Any, cache: Any, plan: FixedM4CapacityPlan, receipt: dict, *,
    session_bank: Any | None, protect_ids: Sequence[int],
) -> bool:
    """Resize the held QSA buffers the admission priced, or keep the request eager.

    Each layer asks for its own new bytes before any of them is allocated
    (``_qwen4_fixed_m4_layer_fits``), so memory taken since the admission
    stops the resize between layers, and an allocation the memory refuses
    stops it too. A stopped resize leaves every layer whole, at its old rows
    or the bank's: the request verifies eagerly, as a refused one always
    has, and the next request resizes the rest.
    """

    restore_failure = _take_restore_resize_failure(cache)
    rows = int(plan.resize_rows or 0)
    if rows <= 0:
        return True
    if restore_failure is not None and layers_to_resize(cache, rows):
        # The restore's own resize met an allocation the memory refused, this
        # request (``_resize_restored_qsa_buffers``): the turn verifies
        # eagerly, as a failed resize here always has, and the next request
        # resizes the rest.
        left = layers_to_resize(cache, rows)
        receipt.update(
            engaged=False, reason="memory_gate", resize_layers_left=int(left),
            resize_error=restore_failure,
        )
        _announce_qwen4_fixed_m4_skip(
            f"resizing the conversation's QSA buffers to {rows} rows failed to "
            f"allocate a layer ({left} left to resize): {restore_failure}"
        )
        return False
    failure = None
    try:
        left = resize_qsa_buffers(
            cache,
            rows,
            admit=lambda need: _qwen4_fixed_m4_layer_fits(
                rt, need, session_bank=session_bank, protect_ids=protect_ids,
            ),
        )
    except Exception as exc:
        # The memory refusing a layer's new buffers while they are written
        # (an admission reads live bytes; it cannot promise the allocation)
        # leaves that layer as it was: the request answers on the eager
        # verifier, as a refused layer does. Anything else is not the
        # resize's to absorb.
        if not is_allocation_failure(exc):
            raise
        failure = f"{type(exc).__name__}: {exc}"
    if failure is not None:
        # The failed layer's new buffers went with the exception: wait for
        # the GPU to let go of what it was writing into them, then hand them
        # back to the system.
        mx.synchronize()
        _mlx_release_allocator_cache()
        left = layers_to_resize(cache, rows)
        receipt.update(
            engaged=False, reason="memory_gate", resize_layers_left=int(left),
            resize_error=failure,
        )
        _announce_qwen4_fixed_m4_skip(
            f"resizing the conversation's QSA buffers to {rows} rows failed to "
            f"allocate a layer ({left} left to resize): {failure}"
        )
        return False
    if left == 0:
        return True
    receipt.update(engaged=False, reason="memory_gate", resize_layers_left=int(left))
    _announce_qwen4_fixed_m4_skip(
        f"resizing the conversation's QSA buffers to {rows} rows stopped with "
        f"layers left to resize ({left}): the next layer is over the line"
    )
    return False


def _mlx_live_memory_bytes() -> int:
    """Active plus cached allocator bytes, the admission shed's live term."""

    return int(mx.get_active_memory()) + int(mx.get_cache_memory())


def _mlx_release_allocator_cache() -> int:
    """Return the allocator's cached (free but held) bytes to the system.

    The cache is reclaimable by definition; a gate that counts it as live
    memory refuses work the machine can hold (2026-09-03 W3: after a 100k
    prefill on a 128 GB M5 Max the cache sat at the 96 GiB cap and the
    compiled fixed-M4 lane skipped with "live 103.0 GB + promotion 2.9 GB
    over the 100.0 GB line" while active memory was far lower). Returns the
    bytes released; 0 when nothing was cached or MLX is unavailable.
    """

    try:
        before = int(mx.get_cache_memory())
        if before <= 0:
            return 0
        mx.clear_cache()
        return max(0, before - int(mx.get_cache_memory()))
    except Exception:
        return 0


def _metal_memory_limit_bytes(rt: Any) -> int:
    """The allocator ceiling the serve path pinned at startup.

    The server stamps its applied Metal memory limit on the runtime
    (state.metal_memory_caps["memory_limit_bytes"], the number the prefill
    admission shed measures against); entry points that pinned no caps fall
    back to the memory plan's mirror of that default. 0 when unknown.
    """

    stamped = getattr(rt, "metal_memory_limit_bytes", None)
    if isinstance(stamped, int) and stamped > 0:
        return int(stamped)
    from .memory_plan import detect_total_ram_bytes, usable_engine_bytes

    total = detect_total_ram_bytes()
    return usable_engine_bytes(total) if total else 0


#: Allocator bytes a Flash-Next prefill needs above what is live when it starts
#: and above its own KV growth, at 4,096-row chunks with the block-sparse lane
#: armed from 16K as the lane stamps it.  128 GB M5 Max, cold prompts,
#: 2026-09-18: process peak 98.8 GB at 64K and 100.0 GB at 128K from 88.3 GB
#: live, with 1.9 and 3.7 GB of KV growth, so 8.0 to 8.6 GB.  The 2,048-row plan
#: needs about 1.6 GB less.  Charged linearly in the width.  Since 2026-09-20
#: this flat figure is only the fallback for a runtime whose geometry cannot
#: be read: the three things it is made of are charged one by one below.
_WIDE_PREFILL_TRANSIENT_BYTES_PER_4096_ROWS = 8 * 2**30
#: What one prefill forward holds at once, per row: the expert gather and its
#: intermediates, the widened streams, the GDN tensors.  Read off Friday's
#: chunk trace as process peak minus active memory on the FIRST wide chunk of
#: a request, where nothing else has grown yet: 1.3 GB at 2,972 rows and
#: 1.8 GB at 4,096, so 0.44 MB a row.  Charged at 0.5 MiB.
_WIDE_PREFILL_FORWARD_BYTES_PER_ROW = 512 * 1024
#: Growth that is neither KV nor width: eight boundary snapshots (115 MB each
#: on Flash-Next: 36 conv tails and float32 delta states) and allocator slack.
_WIDE_PREFILL_FIXED_BYTES = 2**30
#: Below the sparse crossover the eager indexer holds, per row and key: a
#: float32 score for each of its 4 heads on every 4-token block, the reduced
#: score, the argpartition ids and the bool mask.
_WIDE_PREFILL_DENSE_INDEXER_BYTES_PER_ROW_KEY = 7
#: The line the fixed-M4 lane's own live gate holds (its PRESSURE_FRACTION).
_WIDE_PREFILL_PRESSURE_FRACTION = 0.97
_WIDE_PREFILL_REFUSED_REASON = (
    "live memory plus this prompt's KV growth plus the wide forward's "
    "transient is over 0.97 of the Metal limit; the stderr line "
    "[qwen4-prefill] carries the arithmetic"
)


def _wide_prefill_pressure_fraction() -> float:
    raw = os.environ.get("MTPLX_QWEN4_PREFILL_WIDE_PRESSURE")
    try:
        value = float(raw) if raw else _WIDE_PREFILL_PRESSURE_FRACTION
    except ValueError:
        value = _WIDE_PREFILL_PRESSURE_FRACTION
    return min(1.0, max(0.5, value))


def _prefill_chunk_env_is_pinned() -> bool:
    """Whether an operator moved the legacy chunk knobs off their defaults.

    Every profile stamps ``MTPLX_PREFILL_CHUNK_SIZE=auto`` with 2,048 for both
    layouts, so the keys being present says nothing.  A number in the single
    knob, or a layout width other than 2,048, is somebody's decision.
    """

    raw = (os.environ.get("MTPLX_PREFILL_CHUNK_SIZE") or "auto").strip().lower()
    if raw != "auto":
        return True
    for name in ("MTPLX_PREFILL_CHUNK_SIZE_DENSE", "MTPLX_PREFILL_CHUNK_SIZE_REPAGE"):
        value = (os.environ.get(name) or "2048").strip()
        if value != "2048":
            return True
    return False


def _wide_prefill_flat_bill() -> bool:
    """``MTPLX_QWEN4_PREFILL_WIDE_BILL=flat`` restores Friday's charge of a
    flat 8 GiB per 4,096 rows on top of the KV growth (the rollback for the
    itemized bill)."""

    raw = (os.environ.get("MTPLX_QWEN4_PREFILL_WIDE_BILL") or "").strip().lower()
    return raw == "flat"


def _qwen4_prefill_geometry(rt: Any) -> dict[str, int] | None:
    """The few model dimensions the wide-chunk memory bill is made of."""

    model = getattr(rt, "model", None)
    text = getattr(model, "language_model", model)
    args = getattr(text, "args", None)
    if args is None:
        args = getattr(getattr(text, "model", None), "args", None)
    layer_types = list(getattr(args, "layer_types", None) or ())
    heads = int(getattr(args, "num_attention_heads", 0) or 0)
    if not layer_types or heads <= 0:
        return None
    n_gdn = sum(1 for kind in layer_types if kind == "linear_attention")
    n_qsa = len(layer_types) - n_gdn
    conv_dim = 2 * int(getattr(args, "linear_num_key_heads", 0) or 0) * int(
        getattr(args, "linear_key_head_dim", 0) or 0
    ) + int(getattr(args, "linear_num_value_heads", 0) or 0) * int(
        getattr(args, "linear_value_head_dim", 0) or 0
    )
    stream = int(getattr(args, "hidden_size", 0) or 0) * int(
        getattr(args, "hc_count", 0) or 1
    )
    ple_layers = len(list(getattr(args, "ple_layer_ids", None) or ()))
    if n_qsa <= 0 or conv_dim <= 0:
        return None
    return {
        "heads": heads,
        "n_qsa": n_qsa,
        "hidden": int(getattr(args, "hidden_size", 0) or 0),
        # bf16 bytes of pre-conv stream one row keeps alive across all the
        # recurrent layers when the chunk eval does not name their states.
        "pinned_bytes_per_row": 2 * (n_gdn * conv_dim + ple_layers * stream),
    }


def _qwen4_prefill_midloop_armed() -> bool:
    try:
        from mtplx.models.qwen4_exp import prefill_midloop_eval_setting

        return int(prefill_midloop_eval_setting()) > 0
    except Exception:
        return False


def _qwen4_dense_attention_keys(rows: int, prompt_tokens: int) -> int:
    """The longest key length a DENSE forward of ``rows`` rows can see.

    The sparse lane serves a forward whose earliest query has the crossover's
    worth of history, so a dense forward has less than that and sees fewer
    than ``crossover + rows`` keys.  A Mac whose sparse lane is off stays dense
    at every length.
    """

    prompt_tokens = max(0, int(prompt_tokens))
    try:
        from mtplx.models.qwen4_exp import _qsa_prefill_enabled, _qsa_prefill_flash_floor

        if not _qsa_prefill_enabled():
            return prompt_tokens
        return min(prompt_tokens, int(_qsa_prefill_flash_floor(int(rows))) + int(rows))
    except Exception:
        return prompt_tokens


def _qwen4_wide_prefill_need(
    rt: Any, *, rows: int, prompt_tokens: int, per_token: int
) -> dict[str, int]:
    """The bill for prefilling ``prompt_tokens`` in ``rows``-row forwards.

    Friday's flat 8 GiB was three things, none of which grows with the prompt:
    the pre-conv streams the recurrent layers keep alive to the end of a
    forward (3.1 GB at 4,096 rows; not charged while the model hands finished
    layers to the GPU mid-loop, MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL), the score
    matrix stock attention materializes below the sparse crossover (24 heads
    x rows x keys in bf16: 3.2 GB at 4,096 rows and 16K keys), and the
    forward's own intermediates (1.8 GB).  Each is charged for what it is, so
    a lower crossover or a narrower rung is billed less and a Mac without the
    sparse lane is billed the whole dense matrix.

    The score matrix and the expert intermediates belong to different blocks
    of a layer and the dense forwards run while the KV is still short, so the
    bill is the larger of two moments, not their sum: the last dense forward
    (its KV so far, the score matrix, half the forward's own transient for
    what may still be in flight) and the last forward of the prompt (all of
    the KV, the forward's transient).  Friday's forced 128K trace is the
    receipt: the process peak was set in the 12K to 16K chunk, 4.4 GB over
    active memory, and did not rise again while the KV grew by 3.3 GB more.
    """

    rows = int(rows)
    prompt_tokens = max(0, int(prompt_tokens))
    geometry = None if _wide_prefill_flat_bill() else _qwen4_prefill_geometry(rt)
    per_token = max(0, int(per_token))
    if geometry is None:
        kv = prompt_tokens * per_token
        transient = (_WIDE_PREFILL_TRANSIENT_BYTES_PER_4096_ROWS * rows) // 4096
        return {"kv_bytes": kv, "transient_bytes": transient, "need_bytes": kv + transient}
    if bool(getattr(rt, "mtp_enabled", False)):
        # The draft head's own cache (one more layer of the same geometry)
        # and the committed history's hidden row.  128K cold on a 128 GB M5
        # Max, 2026-09-20: active memory grew 33.7 KB a token between 12K and
        # 115K where the trunk's own geometry says 28.4; this charges 35.9.
        per_token += per_token // max(1, geometry["n_qsa"]) + 2 * geometry["hidden"]
    kv = prompt_tokens * per_token
    forward = _WIDE_PREFILL_FORWARD_BYTES_PER_ROW * rows
    keys = _qwen4_dense_attention_keys(rows, prompt_tokens)
    # The score matrix is as tall as the query rows alive at once: the whole
    # forward, or the tallest slice plus one when the dense lane runs in
    # query-row slices (mtplx.kernels.prefill_dense_rows; the forward's own
    # rows with that lever off).
    from mtplx.kernels.prefill_dense_rows import billed_rows as _dense_plane_rows

    dense = keys * (
        2 * geometry["heads"] * _dense_plane_rows(rows)
        + _WIDE_PREFILL_DENSE_INDEXER_BYTES_PER_ROW_KEY * rows
    )
    at_last_dense_forward = keys * per_token + dense + forward // 2
    at_last_forward = kv + forward
    # Naming the recurrent states in the chunk eval frees the pre-conv streams
    # BETWEEN chunks; inside a forward they all live to the end of the tape
    # unless the model hands finished layers to the GPU mid-loop (128K cold,
    # 4,096 rows, states named, one eval per forward: process peak 4.8 GB over
    # active memory, which is these 3.1 GB plus the forward's own 1.8).
    pinned = 0 if _qwen4_prefill_midloop_armed() else geometry["pinned_bytes_per_row"] * rows
    need = max(at_last_dense_forward, at_last_forward) + pinned + _WIDE_PREFILL_FIXED_BYTES
    return {
        "kv_bytes": int(kv),
        "forward_bytes": int(forward),
        "dense_attention_bytes": int(dense),
        "dense_attention_keys": int(keys),
        "pinned_stream_bytes": int(pinned),
        "fixed_bytes": int(_WIDE_PREFILL_FIXED_BYTES),
        "transient_bytes": int(need - kv),
        "need_bytes": int(need),
    }


#: The rung between 4,096 rows and the 2,048-row plan.  12 Nov 2026, 128 GB M5
#: Max: after any earlier request in the same process a cold 131K prompt was
#: 224 MB short of the 4,096-row bill, so it ran at 2,048 rows, 1,808 tok/s
#: against 2,028 at 4,096 (rows n4d1-1112-0727/02-candk0 against
#: n4a4-1112-0627/01-cand).  There the admission billed 7.47 GB of growth at
#: 4,096 rows and 6.40 GB at 2,048, so 3,072 rows bill about 0.54 GB less than
#: 4,096 (0.5 MiB of forward a row; 0.7 MiB more a row of pinned streams where
#: the mid-loop eval is off).  It runs every kernel the other widths run: the
#: routed experts take MLX's 32-row-tile regime as at 2,048 (30,720 routed
#: rows, under 64 rows an expert), the hyper-connection down product splits K
#: as at 2,048 (under 3,414 rows), the
#: compiled indexer captures it as a third width, and every per-process proof
#: covers it (the hyper-connection levers prove themselves once for its row
#: count).  Like 4,096 against 2,048, it is not the same bits as the other
#: widths: chunk boundaries and those two MLX regimes move rounding.
_WIDE_PREFILL_MID_RUNG = 3072
#: Offered only when this is set (1, true, yes, on): the rung is built and
#: proven on the tiny pack, and no window has timed it on the real one yet
#: (12 Nov: the lead's rule for what is unmeasured at the release cut).
_WIDE_PREFILL_MID_RUNG_ENV = "MTPLX_QWEN4_PREFILL_MID_RUNG"


def _wide_prefill_rungs(wide: int) -> list[int]:
    """Widths to try, widest first: the stamped width, the powers of two below
    it down to 4,096, then 3,072 where ``MTPLX_QWEN4_PREFILL_MID_RUNG`` offers
    it.  2,048 is the refusal, not a rung."""

    rungs = [int(wide)]
    step = 1 << (int(wide) - 1).bit_length()
    while step > 4096:
        step //= 2
        if step < wide:
            rungs.append(step)
    if int(wide) > _WIDE_PREFILL_MID_RUNG and _env_truthy(_WIDE_PREFILL_MID_RUNG_ENV):
        rungs.append(_WIDE_PREFILL_MID_RUNG)
    return rungs


def qwen4_wide_prefill_rungs(rt: Any, *, prompt_tokens: int) -> list[int]:
    """The wide prefill widths this prompt may run, widest first, before any
    memory is read; empty when the lane is off, the chunk knobs are pinned,
    or the prompt fits one default chunk.

    These are the candidates both deciders price: the serve path hands them
    to the prefill admission, which prices every width with the rest of the
    request after anything it reclaims and settles on the widest that fits
    (``mtplx.server.prefill_safety.settle_wide_prefill_chunk``);
    ``qwen4_wide_prefill_chunk_tokens`` is the stand-alone gate for a request
    no admission priced.
    """

    wide = _env_int("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", 0)
    if wide <= 2048 or _prefill_chunk_env_is_pinned():
        return []
    prompt_tokens = max(0, int(prompt_tokens))
    if prompt_tokens <= 2048:
        return []
    # A rung the prompt cannot fill buys nothing over the next one down.
    rungs = [rung for rung in _wide_prefill_rungs(wide) if rung < 2 * prompt_tokens]
    return rungs or [wide]


def qwen4_wide_prefill_chunk_tokens(
    rt: Any, *, prompt_tokens: int, receipt: dict | None = None
) -> int | None:
    """The wider prefill chunk this request may use, or None for the default.

    ``MTPLX_QWEN4_PREFILL_WIDE_CHUNK`` names the width (the Flash-Next speed
    lane stamps 4096 on tensor-unit GPUs; unset or 0 means off).  Routed
    experts cost 5.6 microseconds per token per layer at 2,048 rows and 3.5 at
    4,096 on an M5 Max, so a cold prompt runs its wide chunks at about 1,820
    tok/s instead of 1,760, and the block-sparse attention lane that arms with
    them holds 1,125 tok/s from 16K of history where the masked dense lane has
    fallen to 700.

    Per request and never sticky: a width is granted only while live
    allocator bytes, the prompt's own KV growth and that width's itemized
    transient (``_qwen4_wide_prefill_need``) stay under 0.97 of the Metal
    limit (``MTPLX_QWEN4_PREFILL_WIDE_PRESSURE``).  The stamped width is
    tried first, then the powers of two below it down to 4,096, then 3,072
    where ``MTPLX_QWEN4_PREFILL_MID_RUNG`` offers it, so a stamp of 8,192
    degrades to 4,096 (and 3,072) before it degrades to a refusal.  A refusal
    is the 2,048-row plan, which is what shipped through 2.11.3, so the gate
    can only ever give memory back.  An operator who moves the
    ``MTPLX_PREFILL_CHUNK_SIZE`` knobs off their profile defaults is obeyed
    here, and ``--prefill-chunk-tokens`` never reaches this function.
    """

    rungs = qwen4_wide_prefill_rungs(rt, prompt_tokens=prompt_tokens)
    if not rungs:
        return None
    wide = _env_int("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", 0)
    prompt_tokens = max(0, int(prompt_tokens))
    limit = _metal_memory_limit_bytes(rt)
    if limit <= 0:
        return wide
    per_token = _qwen4_fixed_m4_promotion_bytes_per_token(rt)
    line = int(limit * _wide_prefill_pressure_fraction())
    live = _mlx_live_memory_bytes()
    released = False
    granted: int | None = None
    bill: dict[str, int] = {}
    billed = 0
    for rung in rungs:
        billed = int(rung)
        bill = _qwen4_wide_prefill_need(
            rt, rows=rung, prompt_tokens=prompt_tokens, per_token=per_token
        )
        if live + bill["need_bytes"] > line and not released:
            # The allocator cache is free memory the allocator is holding.
            _mlx_release_allocator_cache()
            live = _mlx_live_memory_bytes()
            released = True
        if live + bill["need_bytes"] <= line:
            granted = rung
            break
    if receipt is not None:
        receipt.update(
            wide_chunk_tokens=wide,
            granted=granted is not None,
            granted_chunk_tokens=int(granted or 0),
            # The rung the bill below is for: the granted one, or the last
            # (narrowest) one tried before the 2,048-row plan.
            billed_chunk_tokens=billed,
            live_bytes=int(live),
            threshold_bytes=int(line),
            **bill,
        )
    if granted is None:
        _note_demotion("qwen4_wide_prefill_chunk_refused", _WIDE_PREFILL_REFUSED_REASON)
        try:
            print(
                f"[qwen4-prefill] {wide}-row chunk not granted for this request, "
                f"2,048-row plan: prompt {prompt_tokens} tokens, live "
                f"{live / 1e9:.1f} GB + need {bill['need_bytes'] / 1e9:.1f} GB "
                f"(KV {bill['kv_bytes'] / 1e9:.1f}, transient "
                f"{bill['transient_bytes'] / 1e9:.1f}) over the "
                f"{line / 1e9:.1f} GB line",
                file=sys.stderr,
                flush=True,
            )
        except Exception:
            pass
    return granted


_FIXED_M4_RETIRED_SKIP_REASON = (
    "the compiled verifier failed to dispatch on this GPU earlier in this "
    "process and was retired; see the fixed_m4_dispatch_retired reason"
)
_COPY_ROUND_EAGER_REASON = (
    "copy-block rounds on the batched lane run the eager forward until the "
    "native executor has the window's program (full-length blocks on a "
    "bucketed rows-gather fixed-M4 bank, past the window's warm calls; the "
    "request log's compiled_verify.fixed_m4_copy_windows says why a round "
    "ran eager; MTPLX_FIXED_M4_COPY_WINDOWS=0 keeps every block eager)"
)


def _announce_qwen4_fixed_m4_skip(reason: str) -> None:
    _note_demotion("fixed_m4_lane_skipped", reason)
    try:
        print(
            "[qwen4-fixed-M4] lane skipped for this request, plain eager "
            f"batched verify: {reason}",
            file=sys.stderr,
            flush=True,
        )
    except Exception:
        pass


def _qwen4_fixed_m4_lane_fits(
    rt: Any, *, prompt_tokens: int, session_bank: Any | None = None,
    prompt_ids: list[int] | None = None, receipt: dict | None = None,
    capacity_plan: FixedM4CapacityPlan | None = None,
    held_cache: Any | None = None,
) -> bool:
    """Per-request memory gate for the strict fixed-M4 lane.

    The promotion copies every QSA layer's state into padded banks (about
    28,416 bytes per context token, again at each growth boundary), an
    adder plain main never pays. Receipt 2026-09-02, 250k on a 128 GB
    machine: the lane's 7.1 GB promotion adder pushed the request into a
    507 while plain main ran. A skipped request constructs no bank and is
    byte-for-byte the plain eager batched path.

    ``held_cache`` is the request's cache when the one-copy store keeps the
    conversation in it, and the promotion is priced on what the bank does
    with its QSA buffers (``_qwen4_fixed_m4_promotion_bill``): adopting
    buffers the prefill sized for it allocates nothing, and resizing buffers
    at other rows costs the rows they gain plus one layer's new buffers.
    The compiled lane no longer competes with the conversation it serves.

    MTPLX_QWEN4_FIXED_M4_MAX_CONTEXT is an operator belt in prompt tokens;
    0 or unset leaves the live gate alone in charge: live allocator bytes
    plus the promotion adder (the bank rows the promotion allocates, prompt
    plus the initial growth reserve rounded up to the lane's capacity rule
    and bucket, at the geometry's bytes per token) must stay under 0.97 of
    the Metal limit.
    """

    prompt_tokens = max(0, int(prompt_tokens))
    ceiling = _env_int("MTPLX_QWEN4_FIXED_M4_MAX_CONTEXT", 0)
    if ceiling > 0 and prompt_tokens > ceiling:
        _announce_qwen4_fixed_m4_skip(
            f"prompt {prompt_tokens} tokens over "
            f"MTPLX_QWEN4_FIXED_M4_MAX_CONTEXT={ceiling}"
        )
        return False
    per_token = _qwen4_fixed_m4_promotion_bytes_per_token(rt)
    if per_token <= 0:
        _announce_qwen4_fixed_m4_skip("promotion geometry unavailable on this runtime")
        return False
    limit = _metal_memory_limit_bytes(rt)
    if limit <= 0:
        return True
    plan = capacity_plan or FixedM4CapacityPlan.for_request(None, runtime=rt)
    bank_rows = _qwen4_fixed_m4_bank_rows(rt, prompt_tokens, plan)
    held_rows = held_qsa_rows(held_cache) if held_cache is not None else None
    promotion, need, resize_rows = _qwen4_fixed_m4_promotion_bill(
        rt, prompt_tokens, plan, bank_rows, held_cache, held_rows, per_token
    )
    line = int(limit * _QWEN4_FIXED_M4_PRESSURE_FRACTION)
    live = 0 if promotion == "adopted" else _mlx_live_memory_bytes()
    if live + need > line and plan.bucket:
        # A bucket must never evict an idle session or disable a compiled
        # lane whose original allocation fits. Allocation consumes this same
        # plan, including the admission decision to use the smaller bank.
        plan.bucket = 0
        bank_rows = _qwen4_fixed_m4_bank_rows(rt, prompt_tokens, plan)
        promotion, need, resize_rows = _qwen4_fixed_m4_promotion_bill(
            rt, prompt_tokens, plan, bank_rows, held_cache, held_rows, per_token
        )
    if promotion == "adopted":
        if receipt is not None:
            receipt.update(
                promotion_bytes=0,
                promotion_rows=bank_rows,
                held_rows=int(held_rows),
                capacity_bucket=plan.bucket,
                reserve_tokens=plan.reserve_tokens,
                promotion="adopted",
            )
        return True
    if held_cache is not None:
        # Read by the request (_qwen4_fixed_m4_resize_held) once admitted.
        plan.resize_rows = resize_rows if promotion == "resized" else 0
    if receipt is not None:
        receipt.update(
            live_bytes_before=live,
            promotion_bytes=need,
            promotion_rows=bank_rows,
            capacity_bucket=plan.bucket,
            reserve_tokens=plan.reserve_tokens,
            threshold_bytes=line,
            promotion=promotion,
        )
        if held_cache is not None:
            receipt["held_rows"] = held_rows
    if live + need <= line:
        return True
    # The allocator cache is free memory the allocator is holding; only
    # when it stands between this request and the lane is it released, so
    # the common case pays nothing and the promotion's own allocations
    # reuse the space the prefill scratch left behind.
    released = _mlx_release_allocator_cache()
    if released > 0:
        live = _mlx_live_memory_bytes()
        if live + need <= line:
            return True
    # Idle bank snapshots compete with the faster verifier. Reuse the same
    # protected eviction order as prefill admission, then measure allocator
    # bytes again: evicted logical bytes are not necessarily physical savings.
    reclaim = getattr(session_bank, "shrink_for_admission", None)
    if callable(reclaim) and prompt_ids:
        bank_before = int(session_bank.total_nbytes)
        deficit = max(0, live + need - line)
        chain, terminal = reclaim(
            max(0, bank_before - deficit), protect_tokens=prompt_ids,
            reason="fixed_m4_admission",
        )
        _mlx_release_allocator_cache()
        live = _mlx_live_memory_bytes()
        if receipt is not None:
            receipt.update(bank_bytes_before=bank_before,
                           bank_bytes_after=int(session_bank.total_nbytes),
                           chain_entries_evicted=chain, terminal_entries_evicted=terminal,
                           live_bytes_after=live)
        if live + need <= line:
            return True
    _announce_qwen4_fixed_m4_skip(
        f"prompt {prompt_tokens} tokens: live {live / 1e9:.1f} GB + promotion "
        f"{need / 1e9:.1f} GB over the {line / 1e9:.1f} GB line"
        + (f" (allocator cache released: {released / 1e9:.1f} GB)" if released else "")
    )
    return False


def _defer_repair_eval() -> bool:
    """Leave the post-rejection repair forward lazy (``MTPLX_DEFER_REPAIR_EVAL``).

    The repair re-forward's blocking eval costs ~27ms per rejected round on
    qwen4_exp (2026-08-27 decomposition); deferring it overlaps that GPU work
    with the next round's host-side build. Safe because every cache write is
    a lazy rebind: the next draft eval consumes ``repair_hidden`` and
    materializes the repair graph before any forward builds on top."""
    return env_bool("MTPLX_DEFER_REPAIR_EVAL", default=False)


def _skip_verify_snapshot() -> bool:
    """The single parse of ``MTPLX_SKIP_VERIFY_SNAPSHOT`` (default OFF).

    The serve fast path force-sets this to "1"; whether that is safe is
    decided by the verify strategy, and the server now answers that from an
    explicit list of strategies known to survive without the snapshot
    rather than from a two-element list of the ones that need it.
    """

    return env_bool("MTPLX_SKIP_VERIFY_SNAPSHOT", default=False)


def _draft_confidence_trace() -> bool:
    """Head-cal diagnostic (default OFF): record the draft head's softmax
    p(drafted token) per depth and attribute it to accept/reject at verify.
    Greedy lane only — under temperature the drafted token is not the argmax
    and its shaped distribution is not a raw softmax."""

    return env_bool("MTPLX_DRAFT_CONFIDENCE_TRACE", default=False)


def _draft_confidence_width_threshold() -> float | None:
    """Head-cal leg 2b (default OFF): stop drafting the cycle once the draft
    head's p(drafted) falls below this threshold. The triggering draft is
    KEPT (native gated-stop semantics); only deeper drafts are skipped, so
    committed output tokens are invariant — the knob trades speculation
    width against doomed-draft verify work. Greedy stock loop only."""

    raw = os.environ.get("MTPLX_DRAFT_CONFIDENCE_WIDTH_THRESHOLD", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if 0.0 < value < 1.0 else None


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return int(default)


def _generation_rate_fields(
    *,
    generated_tokens: int,
    elapsed_s: float,
    prompt_eval_time_s: float,
    cache_restore_time_s: float = 0.0,
    non_decode_extra_s: float = 0.0,
) -> dict[str, float]:
    """Split the request span into decode vs everything-before-decode.

    ``non_decode_extra_s`` carries prompt-phase wall time that is neither
    measured prefill compute nor the restore fetch: session-restore
    machinery (snapshot-view COW divergence, lease bookkeeping), pre-first-
    token setup, and the prompt-prefix bank commit. Before it existed, that
    time was silently charged INTO decode_elapsed_s and understated
    decode_tok_s by up to 2.5x on warm long-context turns (probe receipt
    2026-08-30: a 384-token turn at 91K ctx read 21.3 tok/s while its own
    sliding windows ran 50-62 tok/s across a 10.7 s restore stall).
    """
    end_to_end_tok_s = generated_tokens / elapsed_s if elapsed_s > 0.0 else 0.0
    non_decode_elapsed_s = min(
        max(0.0, prompt_eval_time_s)
        + max(0.0, cache_restore_time_s)
        + max(0.0, non_decode_extra_s),
        max(0.0, elapsed_s),
    )
    decode_elapsed_s = max(0.0, elapsed_s - non_decode_elapsed_s)
    decode_tok_s = (
        generated_tokens / decode_elapsed_s if decode_elapsed_s > 0.0 else 0.0
    )
    return {
        "tok_s": decode_tok_s,
        "decode_elapsed_s": decode_elapsed_s,
        "decode_tok_s": decode_tok_s,
        "end_to_end_tok_s": end_to_end_tok_s,
    }


def _normalize_mtp_history_policy(policy: str | None) -> str:
    normalized = (policy or "cycle").strip().lower().replace("-", "_")
    aliases = {
        "full": "committed",
        "lastwindow": "last_window",
        "window": "last_window",
        "none": "cycle",
        "off": "cycle",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"auto", "cycle", "committed", "last_window"}:
        raise ValueError(
            "mtp_history_policy must be 'auto', 'cycle', 'committed', "
            "'full', 'last_window', or 'none'"
        )
    return normalized


def _mtp_history_uses_committed_cache(policy: str) -> bool:
    return _normalize_mtp_history_policy(policy) in {"committed", "last_window"}


def _mtp_history_last_window_tokens() -> int:
    return max(1, _env_int("MTPLX_MTP_HISTORY_LAST_WINDOW", 8192))


def _resolve_mtp_history_policy(requested_policy: str, prompt_tokens: int) -> str:
    requested = _normalize_mtp_history_policy(requested_policy)
    env_policy = os.environ.get("MTPLX_MTP_HISTORY_POLICY")
    # Honor the env-var override whenever the caller requested either the
    # product default "committed" or the auto-resolution path. This keeps
    # diagnostic history-policy overrides reachable from the server hot path.
    if env_policy and requested in ("committed", "auto"):
        requested = _normalize_mtp_history_policy(env_policy)
    if requested != "auto":
        return requested
    threshold = max(
        1,
        _env_int("MTPLX_MTP_HISTORY_LAST_WINDOW_THRESHOLD", 16384),
    )
    return "last_window" if int(prompt_tokens) >= threshold else "committed"


def bank_history_policy_family() -> str:
    """``cycle`` or ``committed``: the history family an MTP runtime banks under.

    ``restore_or_prefill_prompt_state`` resolves the operator's
    ``MTPLX_MTP_HISTORY_POLICY`` over the requested ``committed`` and runs its
    own bank lookups and prompt store under that answer, so every other store,
    lookup and fingerprint of the runtime has to name the same family, or the
    conversation saved at the end of a turn is never found by the next one.
    ``last_window`` and ``auto`` keep the committed history cache, and the bank
    treats them as ``committed``.
    """
    return "cycle" if _resolve_mtp_history_policy("committed", 0) == "cycle" else "committed"


#: Per-chunk prefill timings for the most recent chunked prompt prefill.
#: Written on BOTH A/B arms (the scope below is entered unconditionally) and
#: read by the PR #391 harness abba_driver.py.  Bounded and replaced wholesale at
#: each scope entry, so it can never grow across a session.
_PREFILL_CHUNK_RECORDS: list[dict[str, float]] = []
_PREFILL_CHUNK_RECORD_CAP = 512


def prefill_chunk_records() -> list[dict[str, float]]:
    """Per-chunk wall and PLE-gather time for the last chunked prefill."""

    return [dict(record) for record in _PREFILL_CHUNK_RECORDS]


def _record_prefill_chunk(**fields: float) -> None:
    if len(_PREFILL_CHUNK_RECORDS) < _PREFILL_CHUNK_RECORD_CAP:
        _PREFILL_CHUNK_RECORDS.append(fields)


def _prefill_forwards() -> dict[str, list]:
    """The forwards of the read that just ran, for the request log; empty
    when nothing was read.

    Per forward: its rows, its wall, and the part of that wall it waited for
    its n-gram rows (host time: the GPU has nothing to do meanwhile). A read's
    rate is these three: a forward costs about the same to start whatever its
    width, so a turn that adds 700 tokens reads at half the rate of one that
    adds 7,000 at the same context, and a wait for rows not yet in memory is
    time no kernel can win back.
    """

    records = _PREFILL_CHUNK_RECORDS
    if not records:
        return {}
    return {
        "rows": [int(record["end"] - record["start"]) for record in records],
        "wall_s": [round(float(record["wall_s"]), 4) for record in records],
        "ngram_wait_s": [
            round(float(record.get("ple_gather_s") or 0.0), 4) for record in records
        ],
    }


def _prefill_chunk_trace_enabled() -> bool:
    """``MTPLX_PREFILL_CHUNK_TRACE=1``: a measuring instrument, off by default."""

    return _env_truthy("MTPLX_PREFILL_CHUNK_TRACE")


def _annotate_prefill_chunk(**fields: float) -> None:
    """Add the after-forward costs of the chunk just recorded (trace only)."""

    if _PREFILL_CHUNK_RECORDS:
        _PREFILL_CHUNK_RECORDS[-1].update(fields)


from mtplx.model_scheduler import current_owner_scheduler as _current_owner_scheduler


def _yield_prefill_chunk_to_higher_priority() -> int:
    """Yield cleanly at a chunk boundary when a higher-priority request is waiting.

    Lock-free fast path (one TLS lookup + integer comparison) when no higher-
    priority foreground request is queued. When yielding, saves and restores
    module-global chunk timing records and ``MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS``
    so the preempted prefill resumes with intact state.
    """
    scheduler = _current_owner_scheduler()
    if scheduler is None or not scheduler.has_higher_priority_pending():
        return 0
    saved_chunk_records = list(_PREFILL_CHUNK_RECORDS)
    had_ctx_tokens = "MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS" in os.environ
    saved_ctx_tokens = os.environ.get("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS")
    try:
        return int(scheduler.yield_to_higher_priority())
    finally:
        _PREFILL_CHUNK_RECORDS[:] = saved_chunk_records
        if had_ctx_tokens and saved_ctx_tokens is not None:
            os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"] = saved_ctx_tokens
        else:
            os.environ.pop("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS", None)


def _prefill_chunk_memory_fields() -> dict[str, float]:
    try:
        return {
            "active_gb": round(mx.get_active_memory() / 1e9, 3),
            "cache_gb": round(mx.get_cache_memory() / 1e9, 3),
            "peak_gb": round(mx.get_peak_memory() / 1e9, 3),
        }
    except Exception:
        return {}


def _emit_prefill_chunk_trace(label: str, **totals: float) -> None:
    """One stderr line per chunked prefill: every chunk's split and the totals."""

    try:
        print(
            "prefill_chunk_trace="
            + json.dumps(
                {
                    "lane": label,
                    "totals": {k: round(float(v), 4) for k, v in totals.items()},
                    "chunks": [
                        {k: round(float(v), 4) for k, v in record.items()}
                        for record in _PREFILL_CHUNK_RECORDS
                    ],
                }
            ),
            file=sys.stderr,
            flush=True,
        )
    except Exception:
        pass


def _ple_stage_seconds() -> float:
    """Cumulative host time inside the PLE n-gram stage gather, or 0.0."""

    try:
        from mtplx.models.qwen4_exp import ple_stage_seconds

        return float(ple_stage_seconds())
    except Exception:
        return 0.0


def _resolve_ple_lookahead_hook(rt, attribute: str = "ple_prefill_lookahead"):
    """Find the object that owns ``ple_prefill_lookahead``.

    The PLE stage lives on the INNER text model, two wrappers below the
    runtime: ``rt.model`` -> ``language_model`` (the house shape) -> ``model``.
    Walking only the first level is what made the 2026-09-01 candidate arm
    inert: ``TextModel`` has no such attribute, the scope yielded None, and the
    arm measured the control while wearing the candidate's label.  Search the
    chain instead of hard-coding one depth, and let the caller decide what a
    miss means.
    """

    seen = []
    node = getattr(rt, "model", None)
    for _ in range(4):
        if node is None or any(node is other for other in seen):
            break
        seen.append(node)
        hook = getattr(node, attribute, None)
        if callable(hook):
            return hook
        node = getattr(node, "language_model", None) or getattr(
            node, "model", None
        )
    return None


def _reject_unwired_ple_lookahead(loop: str) -> None:
    """Fail fast when an armed PLE lookahead meets an unwired prefill loop."""

    from mtplx.ple_prefill_lookahead import reject_unwired_prefill_loop

    reject_unwired_prefill_loop(loop)


@contextlib.contextmanager
def _ple_prefill_lookahead_scope(rt, body, spans):
    """Arm the model's PLE prefill lookahead for this chunked prefill.

    Entered on BOTH arms, so it also owns the per-chunk timing records.  With
    MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD unset this yields a no-op scope and the
    prefill loop below behaves exactly as before.

    When the flag IS armed, an unresolvable hook raises HERE rather than
    fourteen seconds later with an empty receipt.
    """

    _PREFILL_CHUNK_RECORDS.clear()
    hook = _resolve_ple_lookahead_hook(rt)
    if hook is None or not body:
        from mtplx.ple_prefill_lookahead import enabled as _lookahead_enabled

        if hook is None and body and _lookahead_enabled():
            from mtplx.ple_prefill_lookahead import inertness_verdict

            inertness_verdict(
                "no_lookahead_hook",
                "MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD=1 but nothing under "
                f"{type(getattr(rt, 'model', None)).__name__} exposes "
                "ple_prefill_lookahead; this architecture cannot serve the lane",
            )
        yield None
        return
    from mtplx.ple_prefill_lookahead import prefill_lookahead_scope

    with prefill_lookahead_scope(hook(body, list(spans))) as lookahead:
        yield lookahead


def _predicted_first_prefill_span(
    prompt_ids,
    *,
    stable_prefix_len=None,
    session_bank=None,
    vision_splice=None,
    rt=None,
):
    """The span ``_prefill_committed_mtp_history_streaming`` will open with.

    Predicted from the prompt alone, at request arrival, because that is the
    only place where there is still host work left to hide the gather behind.
    It is derived from the SAME two helpers the prefill loop chooses between,
    never a restatement of their arithmetic, and it declines rather than
    guesses:

    * the plain chunk grid is what runs whenever boundary capture is off, and
      ``gdn_boundary_sink is None`` settles that without a cache (the extra
      ``_cache_has_recurrent_entries`` term can only turn capture OFF);
    * when capture is possible, the tail grid may cut the first chunk too --
      it does on a single-chunk prompt -- so both plans are built and the span
      is returned only if they agree on chunk 1.

    A wrong prediction is not an exactness risk (the payload is accepted only
    after its token ids compare equal to the ones `stage` was called with), but
    it is wasted worker time, so it is worth being exact here.
    """

    body_len = len(prompt_ids) - 1
    if body_len <= 0:
        return None
    if not _sustained_prefill_enabled():
        # The non-streaming prefill takes a different loop entirely and the
        # lane is not wired to it.
        return None
    plain = _iter_prefill_chunk_spans(body_len)
    if not plain:
        return None
    may_capture = (
        session_bank is not None
        and vision_splice is None
        and _gdn_boundary_capture_enabled()
    )
    if not may_capture:
        return plain[0]
    if (
        rt is not None
        and _resolve_inforward_boundary_hooks(rt, vision_splice=vision_splice)
        is not None
    ):
        # Boundaries recorded inside the forwards: the loop runs the plain
        # grid whatever the tail looks like.
        return plain[0]
    # The same edges the cold prefill will cut: the stable prompt-prefix
    # edge and the end of the prompt's system segment.
    shared = _system_prompt_end(rt, prompt_ids) if rt is not None else None
    cold_edges: tuple[int, ...] = tuple(
        sorted(
            {
                int(edge)
                for edge in (stable_prefix_len, shared)
                if edge is not None and 0 < int(edge) < body_len
            }
        )
    )
    grid = _prefill_spans_with_tail_grid(
        body_len,
        tail_interval=_gdn_boundary_tail_interval(),
        mandatory_edges=cold_edges,
    )
    if grid and tuple(grid[0]) == tuple(plain[0]):
        return plain[0]
    return None


def _bank_may_preempt_first_span(session_bank, prompt_ids, span) -> bool:
    """Whether a session-bank restore can move the prefill past ``span``'s start.

    Every restore lane (exact, near-prefix, block-prefix) begins by matching
    at least the block-restore minimum of the prompt against a RAM entry, so
    a RAM entry sharing that much prefix is the necessary condition for the
    prefill to start anywhere but token 0.  Cheap by construction (one slice
    compare per entry, no cold-tier scan) and duck-typed: banks without the
    probe are treated as unable to preempt, which keeps the pre-2026-09-03
    behaviour for them.
    """

    if session_bank is None or not prompt_ids:
        return False
    probe = getattr(session_bank, "shares_ram_prefix", None)
    if not callable(probe):
        return False
    block_min_match = max(
        1, _env_int("MTPLX_SESSION_BLOCK_PREFIX_MIN_MATCH_TOKENS", 512)
    )
    span_end = int(span[1]) if span is not None else block_min_match
    try:
        return bool(
            probe(prompt_ids, min_tokens=min(block_min_match, max(1, span_end)))
        )
    except Exception:
        return False


def _with_ple_first_gather_early(fn):
    """Start the first prefill chunk's PLE gather at request arrival.

    A decorator rather than a ``with`` inside the body because
    ``restore_or_prefill_prompt_state`` returns from a dozen places (every
    session-bank restore lane is one), and every one of them must release the
    worker.  Off by default; with MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY unset this
    is one contextvar set and a ``None`` yield.
    """

    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        rt = args[0] if args else kwargs.get("rt")
        prompt_ids = args[1] if len(args) > 1 else kwargs.get("prompt_ids")
        with _ple_first_gather_early_scope(
            rt,
            prompt_ids,
            stable_prefix_len=kwargs.get("stable_prefix_len"),
            session_bank=kwargs.get("session_bank"),
            vision_splice=kwargs.get("vision_splice"),
        ):
            return fn(*args, **kwargs)

    return wrapper


@contextlib.contextmanager
def _ple_first_gather_early_scope(
    rt, prompt_ids, *, stable_prefix_len=None, session_bank=None, vision_splice=None
):
    """Arm the model's first-chunk PLE gather for this request."""

    from mtplx.ple_prefill_lookahead import (
        early_enabled as _early_enabled,
        first_gather_early_scope,
    )

    if not _early_enabled() or not prompt_ids:
        with first_gather_early_scope(
            None, None if prompt_ids else "empty_prompt"
        ):
            yield None
        return
    hook = _resolve_ple_lookahead_hook(rt, "ple_first_gather_early")
    if hook is None:
        from mtplx.ple_prefill_lookahead import inertness_verdict

        inertness_verdict(
            "no_first_gather_hook",
            "MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY=1 but nothing under "
            f"{type(getattr(rt, 'model', None)).__name__} exposes "
            "ple_first_gather_early; this architecture cannot serve the lane",
        )
        with first_gather_early_scope(None, "no_first_gather_hook"):
            yield None
        return
    span = _predicted_first_prefill_span(
        prompt_ids,
        stable_prefix_len=stable_prefix_len,
        session_bank=session_bank,
        vision_splice=vision_splice,
        rt=rt,
    )
    if span is None:
        with first_gather_early_scope(None, "unpredictable_first_span"):
            yield None
        return
    if _bank_may_preempt_first_span(session_bank, prompt_ids, span):
        # The span is predicted from the prompt alone, but the prefill it
        # feeds starts where the session bank's restore leaves off.  A RAM
        # entry sharing the block-restore minimum of prefix means the first
        # chunk is already KV and the prefill -- if any -- begins past it:
        # gathering span 0's rows now is 32,768 preads of pure waste, the
        # chained rest-of-prompt page warm is a 650k-row storm on the
        # sidecar pool for the whole decode, and both compete with the
        # decode's own gathers for the page cache under memory pressure.
        # That was every warm turn of every agent session before 2026-09-03.
        with first_gather_early_scope(None, "bank_prefix_may_serve_first_span"):
            yield None
        return
    early = hook(list(prompt_ids)[:-1], span)
    with first_gather_early_scope(
        early, None if early is not None else "model_declined_span"
    ):
        yield early


def _with_inkling_attention_receipt(fn):
    from functools import wraps

    @wraps(fn)
    def run(rt, *args, **kwargs):
        if getattr(rt, "backend_id", None) == "inkling2_loop":
            from .models.inkling.attention import observe_attention_request
            from .models.inkling.expert_fusion import observe_expert_request
            from .models.inkling.fast.decoder import observe_fast_request
            from .models.inkling.head import observe_projection_routes

            def fast(rt, *args, **kwargs):
                return observe_fast_request(fn, rt, *args, **kwargs)

            def attended(rt, *args, **kwargs):
                return observe_attention_request(fast, rt, *args, **kwargs)

            # The model's own prompt width for this prompt (its length decides it, as it did when the
            # admission priced the request), unless the request or the user named one.
            rows = getattr(rt, "prompt_chunk_rows", None)
            prompt = args[0] if args else kwargs.get("prompt_ids")
            prompt_tokens = len(prompt) if hasattr(prompt, "__len__") else None
            prior_override = current_prefill_chunk_override()
            width = rows(prompt_tokens) if callable(rows) else prior_override
            explicit_width = prior_override is not None and _PREFILL_CHUNK_SIZE_OVERRIDE_EXPLICIT.get()
            with (
                prefill_chunk_size_override(width, explicit=explicit_width),
                observe_projection_routes() as projections,
            ):
                output = observe_expert_request(attended, rt, *args, **kwargs)
                output.stats.inkling_projections = dict(projections)
                return output
        return fn(rt, *args, **kwargs)

    return run


def _with_inkling_convolution_receipt(fn):
    from functools import wraps

    @wraps(fn)
    def run(rt, *args, **kwargs):
        if getattr(rt, "backend_id", None) == "inkling2_loop":
            from .models.inkling.short_conv import observe_convolution_request
            return observe_convolution_request(fn, rt, *args, **kwargs)
        return fn(rt, *args, **kwargs)

    return run


def _runtime_count(rt: MTPLXRuntime, key: str, amount: int = 1) -> None:
    counters = getattr(rt, "diagnostic_counters", None)
    if counters is None:
        return
    counters[key] = int(counters.get(key, 0)) + int(amount)


def _runtime_counter_snapshot(rt: MTPLXRuntime) -> dict[str, int]:
    return {
        str(key): int(value)
        for key, value in getattr(rt, "diagnostic_counters", {}).items()
    }


def _runtime_counter_delta(
    rt: MTPLXRuntime,
    before: dict[str, int],
) -> dict[str, int]:
    current = getattr(rt, "diagnostic_counters", {})
    keys = set(before) | set(current)
    return {
        str(key): int(current.get(key, 0)) - int(before.get(key, 0)) for key in keys
    }


def _attach_runtime_diagnostics(
    stats: "GenerationStats",
    rt: MTPLXRuntime,
    before: dict[str, int],
    *,
    ar_return_hidden: bool | None = None,
) -> None:
    counters = _runtime_counter_delta(rt, before)
    stats.runtime_mtp_enabled = bool(getattr(rt, "mtp_enabled", False))
    if ar_return_hidden is not None:
        stats.ar_return_hidden = bool(ar_return_hidden)
    stats.forward_ar_hidden_calls = int(counters.get("forward_ar_hidden_calls", 0))
    stats.forward_ar_plain_calls = int(counters.get("forward_ar_plain_calls", 0))
    stats.mtp_forward_calls = int(counters.get("draft_mtp_calls", 0))
    stats.make_mtp_cache_calls = int(counters.get("make_mtp_cache_calls", 0))
    stats.update_mtp_cache_calls = int(counters.get("update_mtp_cache_calls", 0))
    stats.mtp_history_append_calls = int(counters.get("mtp_history_append_calls", 0))
    stats.full_logits_tokens_emitted = int(
        counters.get("full_logits_tokens_emitted", 0)
    )
    stats.final_logits_tokens_emitted = int(
        counters.get("final_logits_tokens_emitted", 0)
    )
    stats.logits_tokens_emitted = int(counters.get("logits_tokens_emitted", 0))
    stats.prefill_chunks = int(counters.get("prefill_chunks", 0))
    stats.prefill_chunk_size = _prefill_chunk_size()
    stats.prefill_chunk_cache_cleanup_enabled = _prefill_chunk_cache_cleanup_enabled()
    stats.prefill_chunk_cache_cleanup_every = _prefill_chunk_cache_cleanup_every()
    stats.prefill_chunk_cache_cleanup_events = int(
        counters.get("prefill_chunk_cache_cleanup_events", 0)
    )
    stats.prefill_stock_cache_only_enabled = _prefill_stock_cache_only_enabled()
    stats.prefill_stock_cache_only_calls = int(
        counters.get("prefill_stock_cache_only_calls", 0)
    )
    stats.prefill_omlx_external_enabled = _prefill_omlx_external_enabled()
    stats.prefill_omlx_external_calls = int(
        counters.get("prefill_omlx_external_calls", 0)
    )
    stats.prefill_external_emit_logits_enabled = _prefill_external_emit_logits_enabled()
    stats.prefill_external_cache_only_calls = int(
        counters.get("prefill_external_cache_only_calls", 0)
    )
    owned_attn = stats.owned_attn_kv if isinstance(stats.owned_attn_kv, dict) else {}
    stats.paged_kv_capacity_tokens = int(owned_attn.get("capacity") or 0)
    stats.paged_kv_num_blocks = int(owned_attn.get("num_blocks") or 0)
    stats.paged_active_array_calls = int(owned_attn.get("active_array_calls") or 0)
    stats.paged_active_array_time_s = float(
        owned_attn.get("active_array_time_s") or 0.0
    )
    stats.paged_turboquant = bool(owned_attn.get("turboquant") or False)
    stats.paged_turboquant_k_quant = str(owned_attn.get("turboquant_k_quant") or "")
    stats.paged_turboquant_v_quant = str(owned_attn.get("turboquant_v_quant") or "")
    stats.paged_turboquant_attention_calls = int(
        owned_attn.get("turboquant_attention_calls") or 0
    )
    stats.paged_kv_quant = bool(owned_attn.get("kv_quant") or False)
    stats.paged_kv_quant_mode = str(owned_attn.get("kv_quant_mode") or "")
    stats.paged_kv_quant_attention_calls = int(
        owned_attn.get("kv_quant_attention_calls") or 0
    )
    stats.paged_kv_quant_dequant_calls = int(
        owned_attn.get("kv_quant_dequant_calls") or 0
    )
    stats.paged_kv_quant_dequant_time_s = float(
        owned_attn.get("kv_quant_dequant_time_s") or 0.0
    )
    stats.paged_kv_quant_dequant_tokens = int(
        owned_attn.get("kv_quant_dequant_tokens") or 0
    )
    stats.paged_kv_quant_dequant_memo_hits = int(
        owned_attn.get("kv_quant_dequant_memo_hits") or 0
    )
    stats.paged_kv_quant_dequant_memo_rebuilds = int(
        owned_attn.get("kv_quant_dequant_memo_rebuilds") or 0
    )
    stats.paged_kv_quant_kernel_calls = int(
        owned_attn.get("kv_quant_kernel_calls") or 0
    )
    stats.paged_gqa_sdpa_calls = int(owned_attn.get("gqa_sdpa_calls") or 0)
    gqa_by_route = owned_attn.get("gqa_sdpa_calls_by_route") or {}
    stats.paged_gqa_sdpa_calls_by_route = (
        dict(gqa_by_route) if isinstance(gqa_by_route, dict) else {}
    )
    gqa_by_phase = owned_attn.get("gqa_sdpa_calls_by_phase") or {}
    stats.paged_gqa_sdpa_calls_by_phase = (
        dict(gqa_by_phase) if isinstance(gqa_by_phase, dict) else {}
    )
    gqa_misses = owned_attn.get("gqa_sdpa_route_misses_by_phase_reason") or {}
    stats.paged_gqa_sdpa_route_misses_by_phase_reason = (
        dict(gqa_misses) if isinstance(gqa_misses, dict) else {}
    )
    gqa_misses_by_q = owned_attn.get("gqa_sdpa_route_misses_by_q_len") or {}
    stats.paged_gqa_sdpa_route_misses_by_q_len = (
        dict(gqa_misses_by_q) if isinstance(gqa_misses_by_q, dict) else {}
    )
    gqa_last_miss = owned_attn.get("gqa_sdpa_last_route_miss") or {}
    stats.paged_gqa_sdpa_last_route_miss = (
        dict(gqa_last_miss) if isinstance(gqa_last_miss, dict) else {}
    )
    stats.attention_dense_fallback_calls = int(
        owned_attn.get("dense_fallback_calls") or 0
    )
    stats.prefill_dense_fallback_calls = int(
        owned_attn.get("prefill_dense_fallback_calls") or 0
    )
    stats.decode_dense_fallback_calls = int(
        owned_attn.get("decode_dense_fallback_calls") or 0
    )
    stats.ar_dense_fallback_calls = int(owned_attn.get("ar_dense_fallback_calls") or 0)
    stats.postcommit_dense_fallback_calls = int(
        owned_attn.get("postcommit_dense_fallback_calls") or 0
    )
    bailouts = owned_attn.get("paged_attention_bailouts_by_phase_reason") or {}
    stats.paged_attention_bailouts_by_phase_reason = (
        dict(bailouts) if isinstance(bailouts, dict) else {}
    )
    stats.paged_attention_large_q_path = str(
        owned_attn.get("paged_attention_large_q_path") or ""
    )
    stats.prefill_route = (
        _sustained_prefill_layout()
        if _contiguous_prefill_cache_layout_enabled()
        else stats.paged_attention_large_q_path
    )
    stats.large_q_split_sdpa_fallback_calls = int(
        owned_attn.get("large_q_split_sdpa_fallback_calls") or 0
    )
    large_q_by_phase = (
        owned_attn.get("large_q_split_sdpa_fallback_calls_by_phase") or {}
    )
    stats.large_q_split_sdpa_fallback_calls_by_phase = (
        dict(large_q_by_phase) if isinstance(large_q_by_phase, dict) else {}
    )
    stats.prefill_large_q_split_sdpa_fallback_calls = int(
        owned_attn.get("prefill_large_q_split_sdpa_fallback_calls") or 0
    )
    stats.decode_large_q_split_sdpa_fallback_calls = int(
        owned_attn.get("decode_large_q_split_sdpa_fallback_calls") or 0
    )
    stats.partitioned_paged_calls = int(owned_attn.get("partitioned_paged_calls") or 0)
    partitioned_by_phase = owned_attn.get("partitioned_paged_calls_by_phase") or {}
    stats.partitioned_paged_calls_by_phase = (
        dict(partitioned_by_phase) if isinstance(partitioned_by_phase, dict) else {}
    )
    stats.prefill_partitioned_paged_calls = int(
        owned_attn.get("prefill_partitioned_paged_calls") or 0
    )
    stats.decode_partitioned_paged_calls = int(
        owned_attn.get("decode_partitioned_paged_calls") or 0
    )


def _sustained_prefill_enabled() -> bool:
    return _env_truthy("MTPLX_SUSTAINED_PREFILL")


def _final_logits_prefill_enabled() -> bool:
    return _sustained_prefill_enabled() or _env_falsey(
        "MTPLX_TARGET_EMIT_FULL_PREFILL_LOGITS"
    )


def _prefill_chunk_cache_cleanup_enabled() -> bool:
    return _env_truthy("MTPLX_PREFILL_CHUNK_CACHE_CLEANUP")


def _prefill_chunk_cache_cleanup_every() -> int:
    raw = os.environ.get("MTPLX_PREFILL_CHUNK_CACHE_CLEANUP_EVERY")
    if raw is None or not str(raw).strip():
        return 1
    raw_text = str(raw).strip().lower()
    if raw_text == "auto":
        # Dense layout: cleanup every 4 chunks. The per-chunk
        # synchronize+clear_cache was costing 5-21% prefill throughput with
        # zero memory benefit (A/B 2026-07-05, fresh daemon per arm, max
        # fans, 2048-token chunks: 16k 565->682 pp, 32k 521->547, 64k
        # 423->464, 128k 294->315 tok/s; peak memory byte-identical at
        # 20.7/25.4/30.6/41.5 GB). The repage layout keeps its measured
        # every-2 cadence: its chunk intermediates feed the repage copy and
        # accumulate differently.
        return 2 if _sustained_prefill_layout() == "contiguous_then_repage" else 4
    try:
        return max(1, int(raw_text))
    except ValueError:
        return 1


def _prefill_chunk_cache_cleanup(rt: MTPLXRuntime) -> float:
    if not _prefill_chunk_cache_cleanup_enabled():
        return 0.0
    every = _prefill_chunk_cache_cleanup_every()
    pending = (
        int(rt.diagnostic_counters.get("_prefill_chunks_since_cache_cleanup", 0)) + 1
    )
    rt.diagnostic_counters["_prefill_chunks_since_cache_cleanup"] = pending
    if pending < every:
        return 0.0
    rt.diagnostic_counters["_prefill_chunks_since_cache_cleanup"] = 0
    started = time.perf_counter()
    try:
        mx.synchronize()
    except RuntimeError:
        pass
    mx.clear_cache()
    _runtime_count(rt, "prefill_chunk_cache_cleanup_events")
    return time.perf_counter() - started


def _prefill_stock_cache_only_enabled() -> bool:
    return _env_truthy("MTPLX_PREFILL_STOCK_CACHE_ONLY") and _env_truthy(
        "MTPLX_ALLOW_UNSAFE_PREFILL_STOCK_CACHE_ONLY"
    )


def _unsafe_long_context_prefill_guard_tokens() -> int:
    raw = os.environ.get("MTPLX_UNSAFE_LONG_CONTEXT_PREFILL_GUARD_TOKENS")
    if raw is None or not str(raw).strip():
        return 16384
    try:
        return max(0, int(str(raw).strip()))
    except ValueError:
        return 16384


def _unsafe_long_context_prefill_allowed() -> bool:
    return _env_truthy("MTPLX_ALLOW_UNSAFE_LONG_CONTEXT_PREFILL")


def _assert_safe_long_context_prefill(prompt_tokens: int) -> None:
    if _sustained_prefill_enabled() or _unsafe_long_context_prefill_allowed():
        return
    threshold = _unsafe_long_context_prefill_guard_tokens()
    if threshold <= 0 or int(prompt_tokens) < threshold:
        return
    raise RuntimeError(
        "Blocked unsafe long-context MTP prefill path: "
        f"{int(prompt_tokens)} prompt tokens would use the non-Sustained full "
        "hidden/logits prefill route. Start MTPLX with `--profile sustained` "
        "or run `mtplx config set profile sustained`. To intentionally run "
        "this diagnostic path, set MTPLX_ALLOW_UNSAFE_LONG_CONTEXT_PREFILL=1."
    )


def _prefill_omlx_external_enabled() -> bool:
    return _env_truthy("MTPLX_PREFILL_OMLX_EXTERNAL")


def _prefill_external_cache_only_enabled() -> bool:
    return _prefill_omlx_external_enabled() or _prefill_stock_cache_only_enabled()


def _prefill_external_emit_logits_enabled() -> bool:
    return not _env_falsey("MTPLX_PREFILL_EXTERNAL_EMIT_LOGITS")


def _batched_token_array(token_ids: Any) -> mx.array:
    if hasattr(token_ids, "shape") and hasattr(token_ids, "dtype"):
        if len(token_ids.shape) == 1:
            return token_ids[None]
        return token_ids
    return mx.array([token_ids])


def _prefill_cache_only_forward(
    rt: MTPLXRuntime,
    token_ids: Any,
    cache: Any,
    input_embeddings: Any | None = None,
) -> Any:
    token_array = _batched_token_array(token_ids)
    if not _prefill_external_cache_only_enabled():
        return rt.forward_ar(
            token_array,
            cache=cache,
            return_hidden=False,
            emit_logits=not _final_logits_prefill_enabled(),
            input_embeddings=input_embeddings,
        )
    _runtime_count(rt, "prefill_external_cache_only_calls")
    if _prefill_stock_cache_only_enabled():
        _runtime_count(rt, "prefill_stock_cache_only_calls")
    if _prefill_omlx_external_enabled():
        _runtime_count(rt, "prefill_omlx_external_calls")
    if not _prefill_external_emit_logits_enabled():
        return rt.forward_ar(
            token_array,
            cache=cache,
            return_hidden=False,
            emit_logits=False,
            input_embeddings=input_embeddings,
        )
    if input_embeddings is not None:
        unused_logits = rt.model(
            token_array, cache=cache, input_embeddings=input_embeddings
        )
    else:
        unused_logits = rt.model(token_array, cache=cache)
    del unused_logits
    return None


def _forward_ar_optional_hidden(
    rt: MTPLXRuntime,
    token_array: Any,
    *,
    cache: Any,
    hidden_variant: str | None,
    emit_logits: bool = True,
    logits_keep: int | None = None,
    input_embeddings: Any | None = None,
) -> tuple[Any, Any]:
    """`forward_ar` as (logits, hidden), with hidden None on target-only runtimes.

    Only request hidden states from a runtime that can produce them. Target-only
    AR runtimes (laguna_ar) have no draft head: their forward_ar returns logits
    alone, so an ungated ``return_hidden=True`` unpacks a lone logits array as
    ``(logits, hidden)`` and raises "not enough values to unpack (expected 2,
    got 1)" — the live serving crash in the warm session-restore suffix prefill.
    `hidden_variant` travels only on the hidden branch for the same reason: the
    generic runtime forwards it to the model as a kwarg a stock target does not
    accept. This mirrors the cold prefill path and generate_ar, which both gate
    return_hidden on rt.mtp_enabled. Callers must treat hidden as optional.
    """

    if not rt.mtp_enabled:
        logits = rt.forward_ar(
            token_array,
            cache=cache,
            return_hidden=False,
            emit_logits=emit_logits,
            logits_keep=logits_keep,
            input_embeddings=input_embeddings,
        )
        return logits, None
    return rt.forward_ar(
        token_array,
        cache=cache,
        return_hidden=True,
        hidden_variant=hidden_variant,
        emit_logits=emit_logits,
        logits_keep=logits_keep,
        input_embeddings=input_embeddings,
    )


_DEFAULT_PREFILL_CHUNK_ROWS = 2048
_WIDE_AUTO_PREFILL_CHUNK_ROWS = 4096
_WIDE_AUTO_PREFILL_MIN_RAM_BYTES = 48 * 1024**3
_WIDE_AUTO_PREFILL_MIN_HEADROOM_BYTES = 12 * 1024**3
_TAIL_COALESCE_MIN_CHUNK_ROWS = 2048
_TAIL_COALESCE_MAX_RATIO = 1.25
_TAIL_COALESCE_MAX_ROWS = 4096
_TAIL_COALESCE_MIN_HEADROOM_BYTES = 1 * 1024**3


def _effective_prefill_ram_bytes() -> int | None:
    """Host total RAM clamped by ``MTPLX_MEMORY_BUDGET`` (``--memory-budget``), or None if unknown."""
    from .memory_plan import detect_total_ram_bytes

    total_ram = detect_total_ram_bytes()
    if total_ram is None or int(total_ram) <= 0:
        return None
    effective = int(total_ram)
    budget = _memory_budget_env_bytes()
    if budget > 0:
        effective = min(effective, budget)
    return effective


def _auto_prefill_available_headroom_bytes(effective_ram_bytes: int) -> int:
    """Estimated free engine memory above currently active MLX allocations."""
    from .memory_plan import usable_engine_bytes

    usable = min(int(usable_engine_bytes(effective_ram_bytes)), int(effective_ram_bytes))
    try:
        active = int(mx.get_active_memory())
    except Exception:
        active = 0
    return max(0, usable - active)


def _auto_default_prefill_chunk_size(context_tokens: int | None = None) -> int:
    """RAM-aware default prefill chunk width when ``MTPLX_PREFILL_CHUNK_SIZE`` is unset.

    48 GiB+ Macs with comfortable headroom (>= 12 GiB above active allocations and estimated KV)
    and no tight ``--memory-budget`` use 4,096 rows to halve MoE weight passes on long prompts;
    <= 36 GiB Macs strictly keep 2,048 rows to protect KV headroom and avoid swap.
    """
    effective_ram = _effective_prefill_ram_bytes()
    if effective_ram is None or effective_ram < _WIDE_AUTO_PREFILL_MIN_RAM_BYTES:
        return _DEFAULT_PREFILL_CHUNK_ROWS
    headroom = _auto_prefill_available_headroom_bytes(effective_ram)
    ctx = context_tokens
    if ctx is None:
        ctx = current_prefill_context_tokens(0)
    if ctx is not None and int(ctx) > 0:
        kv_per_tok = (
            _env_int("MTPLX_DENSE_KV_BYTES_PER_TOKEN", 0)
            or _env_int("MTPLX_DENSE_KV_BYTES_PER_TOKEN_DERIVED", 0)
            or 40960
        )
        headroom -= int(ctx) * int(kv_per_tok)
    if headroom < _WIDE_AUTO_PREFILL_MIN_HEADROOM_BYTES:
        return _DEFAULT_PREFILL_CHUNK_ROWS
    return _WIDE_AUTO_PREFILL_CHUNK_ROWS


def _prefill_tail_coalesce_enabled() -> bool:
    """Whether tiny prefill tails (<= 25% of chunk size and <= 4,096 total) coalesce into the last chunk."""
    return not _env_falsey("MTPLX_PREFILL_TAIL_COALESCE")


def _tail_coalesce_headroom_ok(extra_rows: int) -> bool:
    """Whether merging ``extra_rows`` into the final chunk fits comfortably in available memory."""
    if extra_rows <= 0:
        return True
    effective_ram = _effective_prefill_ram_bytes()
    if effective_ram is None:
        return True
    headroom = _auto_prefill_available_headroom_bytes(effective_ram)
    needed = max(_TAIL_COALESCE_MIN_HEADROOM_BYTES, int(extra_rows) * 1024 * 1024)
    return headroom >= needed


def _explicit_prefill_chunk_cap() -> int | None:
    """Explicit chunk-width cap from request-local override or pinned env, else None."""
    override = _PREFILL_CHUNK_SIZE_OVERRIDE.get()
    if override is not None and _PREFILL_CHUNK_SIZE_OVERRIDE_EXPLICIT.get():
        return max(1, int(override))
    if _prefill_chunk_env_is_pinned():
        return _prefill_chunk_size()
    return None


def _build_prefill_chunk_spans(
    token_count: int,
    chunk_size: int,
    *,
    max_chunk_size: int | None = None,
    check_headroom: bool = True,
) -> list[tuple[int, int]]:
    """Partition ``token_count`` tokens into contiguous ``(start, end)`` spans of ``chunk_size``,
    coalescing a small trailing remainder (``chunk < rem <= min(cap, int(chunk * 1.25))``) into
    the final chunk when ``chunk >= 2048``, no explicit chunk cap forbids expanding, and memory
    headroom allows."""
    if token_count <= 0:
        return []
    chunk = max(1, int(chunk_size))
    cap = _TAIL_COALESCE_MAX_ROWS
    explicit_cap = _explicit_prefill_chunk_cap()
    if explicit_cap is not None:
        cap = min(cap, explicit_cap)
    if max_chunk_size is not None:
        cap = min(cap, max(1, int(max_chunk_size)))
    coalesce = _prefill_tail_coalesce_enabled() and chunk >= _TAIL_COALESCE_MIN_CHUNK_ROWS
    max_coalesced = min(cap, int(chunk * _TAIL_COALESCE_MAX_RATIO))
    spans: list[tuple[int, int]] = []
    start = 0
    while start < token_count:
        rem = token_count - start
        if (
            coalesce
            and chunk < rem <= max_coalesced
            and (not check_headroom or _tail_coalesce_headroom_ok(rem - chunk))
        ):
            spans.append((start, token_count))
            break
        end = min(token_count, start + chunk)
        spans.append((start, end))
        start = end
    return spans


def prefill_max_coalesced_chunk_rows(
    new_tokens: int,
    width: int | None,
    *,
    explicit_cap: bool = False,
) -> int:
    """Widest chunk span ``_build_prefill_chunk_spans`` may run for ``new_tokens`` at ``width``.

    Used by memory admission so tail coalescing is priced at its actual coalesced
    span width whenever it can apply, and capped cleanly when an explicit caller
    or admission width cap forbids expanding past ``width``.
    """
    if width is None:
        return max(1, int(new_tokens))
    w = max(1, int(width))
    body = max(0, int(new_tokens) - 1)
    if body <= 0:
        return 1
    spans = _build_prefill_chunk_spans(
        body,
        w,
        max_chunk_size=(w if explicit_cap else None),
        check_headroom=False,
    )
    if not spans:
        return min(max(1, int(new_tokens)), w)
    return max(end - start for start, end in spans)


def _prefill_chunk_size(context_tokens: int | None = None) -> int:
    """Rows per prefill forward.

    ``context_tokens`` resolves the ``auto`` / unset width for a prompt of that length
    instead of the one being prefilled now (the admission guard prices a
    request before its prefill sets ``MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS``).
    """
    override = _PREFILL_CHUNK_SIZE_OVERRIDE.get()
    if override is not None:
        return max(1, int(override))
    raw_env = os.environ.get("MTPLX_PREFILL_CHUNK_SIZE")
    raw = (raw_env or "").strip().lower()
    if not raw:
        return _auto_default_prefill_chunk_size(context_tokens)
    if raw == "auto":
        layout = (
            _sustained_prefill_layout()
            if context_tokens is None
            else _sustained_prefill_layout(context_tokens)
        )
        if layout == "contiguous_dense_decode":
            return max(1, _env_int("MTPLX_PREFILL_CHUNK_SIZE_DENSE", _DEFAULT_PREFILL_CHUNK_ROWS))
        return max(1, _env_int("MTPLX_PREFILL_CHUNK_SIZE_REPAGE", _DEFAULT_PREFILL_CHUNK_ROWS))
    try:
        return max(1, int(raw))
    except ValueError:
        return _DEFAULT_PREFILL_CHUNK_ROWS


def current_prefill_chunk_override() -> int | None:
    """The request-local width ``prefill_chunk_size_override`` installed, if
    any (a caller's chunk, or the one the memory admission narrowed to)."""

    return _PREFILL_CHUNK_SIZE_OVERRIDE.get()


@contextmanager
def prefill_boundary_hook(hook: Callable[[], None] | None):
    """Call ``hook`` between two spans of this context's cold prompt reads (see ``_PREFILL_BOUNDARY_HOOK``)."""

    token = _PREFILL_BOUNDARY_HOOK.set(hook)
    try:
        yield
    finally:
        _PREFILL_BOUNDARY_HOOK.reset(token)


def _prefill_boundary() -> None:
    hook = _PREFILL_BOUNDARY_HOOK.get()
    if hook is not None:
        hook()


@contextmanager
def prefill_chunk_size_override(chunk_size: int | None, *, explicit: bool = True):
    """Apply a request-local prefill chunk override.

    The legacy env knob remains supported for profiles and CLI diagnostics, but
    the native app needs a live next-request setting. A ContextVar keeps that
    override off process-global environment state. Pass ``explicit=False`` when
    installing an automatic runtime-selected default width (such as Inkling's
    ``prompt_chunk_rows``) so small trailing prefill tails can still coalesce.
    """

    token = _PREFILL_CHUNK_SIZE_OVERRIDE.set(
        None if chunk_size is None else max(1, int(chunk_size))
    )
    exp_token = _PREFILL_CHUNK_SIZE_OVERRIDE_EXPLICIT.set(bool(explicit))
    try:
        yield
    finally:
        _PREFILL_CHUNK_SIZE_OVERRIDE_EXPLICIT.reset(exp_token)
        _PREFILL_CHUNK_SIZE_OVERRIDE.reset(token)


def _iter_prefill_chunks(token_ids: list[int]) -> list[list[int]]:
    if not token_ids:
        return []
    has_explicit_override = (
        _PREFILL_CHUNK_SIZE_OVERRIDE.get() is not None
        and _PREFILL_CHUNK_SIZE_OVERRIDE_EXPLICIT.get()
    )
    if not _sustained_prefill_enabled() and not has_explicit_override:
        return [token_ids]
    chunk_size = _prefill_chunk_size()
    return [
        token_ids[start:end]
        for start, end in _build_prefill_chunk_spans(len(token_ids), chunk_size)
    ]


def _split_spans_at(
    spans: list[tuple[int, int]], edges: tuple[int, ...]
) -> list[tuple[int, int]]:
    """Split contiguous spans so every in-range edge is an exact span end.

    Used to align a prefill chunk boundary with a stable prompt-prefix
    position (the pre-injection boundary of the transient trailing tool
    hint), so the existing gdn-boundary capture records recurrent state
    exactly there. Chunked prefill is mathematically split-invariant; only
    the chunk layout changes. Edges outside (0, total) or already on a
    span end are no-ops.
    """
    if not spans or not edges:
        return spans
    out = spans
    for edge in sorted(set(int(e) for e in edges)):
        split: list[tuple[int, int]] = []
        for start, end in out:
            if start < edge < end:
                split.append((start, edge))
                split.append((edge, end))
            else:
                split.append((start, end))
        out = split
    return out


def _prefill_min_chunk_rows() -> int:
    """``MTPLX_PREFILL_MIN_CHUNK_ROWS``: a final chunk narrower than this is
    merged into the one before it (0 = off, the default).

    MLX runs causal SDPA fused only for 1,024 or more query rows; below that
    it takes an unfused route about 1.9x slower per row at an 80K prefix, so
    a 4,096 + 839 plan pays 3.35 s for the 839 rows instead of ~2.6 s.
    1024 is the value that matches the kernel's threshold.
    """

    raw = os.environ.get("MTPLX_PREFILL_MIN_CHUNK_ROWS", "0")
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 0


def _merge_small_remainder(
    spans: list[tuple[int, int]], min_rows: int
) -> list[tuple[int, int]]:
    """Fold a final chunk narrower than ``min_rows`` into its predecessor.

    The merged chunk is at most ``chunk_size + min_rows - 1`` rows.  Where the
    tail ladder cuts the last chunk (families without in-forward boundary
    capture) no forward gets wider than before: the ladder re-cuts it into
    wide rungs plus the 64-row tail.  A single chunk, or a remainder already
    ``min_rows`` wide, is left as it is.
    """

    if min_rows <= 0 or len(spans) < 2:
        return spans
    (start, _mid), (last_start, end) = spans[-2], spans[-1]
    if end - last_start >= min_rows:
        return spans
    return [*spans[:-2], (start, end)]


def _iter_prefill_chunk_spans(
    token_count: int,
    *,
    mandatory_edges: tuple[int, ...] = (),
    chunk_size: int | None = None,
    max_chunk_size: int | None = None,
) -> list[tuple[int, int]]:
    if token_count <= 0:
        return []
    has_explicit_override = (
        _PREFILL_CHUNK_SIZE_OVERRIDE.get() is not None
        and _PREFILL_CHUNK_SIZE_OVERRIDE_EXPLICIT.get()
    )
    if chunk_size is None and not _sustained_prefill_enabled() and not has_explicit_override:
        return _split_spans_at([(0, token_count)], mandatory_edges)
    resolved_chunk_size = (
        _prefill_chunk_size() if chunk_size is None else max(1, int(chunk_size))
    )
    return _split_spans_at(
        _merge_small_remainder(
            _build_prefill_chunk_spans(
                token_count,
                resolved_chunk_size,
                max_chunk_size=max_chunk_size,
            ),
            _prefill_min_chunk_rows(),
        ),
        mandatory_edges,
    )


def _stepped_prefill_spans(
    spans: list[tuple[int, int]], steps: Any | None
) -> Iterator[tuple[int, int]]:
    """The plan's spans, each cut to the width its chunk boundary allows.

    ``steps`` (``prefill_safety.PrefillWidthSteps``) is asked for the width
    right before each chunk, once the previous chunk has finished; a span is
    cut only after the width stepped below the granted one, so every edge of
    the plan stays an edge. Without steps the plan is yielded unchanged.
    """

    if steps is None:
        yield from spans
        return
    for start, end in spans:
        cut = start
        while cut < end:
            width = int(steps.width_before_chunk(cut))
            stop = end if width >= int(steps.granted) else min(end, cut + max(1, width))
            yield cut, stop
            cut = stop


def _sustained_prefill_layout(context_tokens: int | None = None) -> str:
    """The prefill cache layout for the prompt being prefilled.

    ``context_tokens`` asks for a prompt of that length instead (the
    admission guard prices the layout a request will get before its prefill
    runs); unset, the length is the one the running prefill published.
    """
    layout = (
        os.environ.get("MTPLX_SUSTAINED_PREFILL_LAYOUT", "")
        .strip()
        .lower()
        .replace("-", "_")
    )
    if layout != "auto":
        return layout
    # Canonicalize through the one parser: a raw membership test here missed
    # documented spellings ("8", "8bit", "uint8") that the rest of the stack
    # honours as q8, and silently picked the dense-decode layout for a
    # quantized cache.
    from .kv_quant import paged_kv_quant_mode_from_env

    if paged_kv_quant_mode_from_env() != "off":
        return "contiguous_then_repage"
    if context_tokens is None:
        context_tokens = current_prefill_context_tokens(0)
    dense_max = _dense_decode_max_context()
    if context_tokens > 0 and context_tokens <= dense_max:
        return "contiguous_dense_decode"
    return "contiguous_then_repage"


def prefill_forward_widths(
    rt: Any, prompt_tokens: int, requested: int | None
) -> list[int | None]:
    """The rows one prefill forward of this runtime may run, widest first.

    ``None`` is the uncached part of the prompt in one forward. A backend
    that runs its own prefill answers for itself
    (``rt.prefill_forward_widths``: Gemma 4 chunks at the same widths
    whatever the sustained-prefill switch says). This
    module's prefill loops forward the whole prompt unless sustained prefill
    is on, and then run ``requested`` (a caller's chunk,
    ``--prefill-chunk-tokens``, the Flash-Next wide chunk) or the profile's
    chunk when that is narrower: the width a request can be narrowed to
    (``prefill_chunk_size_override``).
    """

    own = getattr(rt, "prefill_forward_widths", None)
    if callable(own):
        return list(own(int(prompt_tokens), requested))
    if not _sustained_prefill_enabled():
        return [None]
    # A model with its own chunk width (``rt.prompt_chunk_rows``) answers for the default.
    rows = getattr(rt, "prompt_chunk_rows", None)
    default = max(
        1, int(rows(prompt_tokens) if callable(rows) else _prefill_chunk_size(prompt_tokens))
    )
    first = max(1, int(requested)) if requested else default
    return [first, default] if default < first else [first]


def prefill_cache_layout(rt: Any, context_tokens: int) -> str:
    """The cache layout a prefill of ``context_tokens`` gets on this runtime:
    the backend's own answer when it builds its own caches
    (``rt.prefill_cache_layout``), else the sustained-prefill layout."""

    own = getattr(rt, "prefill_cache_layout", None)
    if callable(own):
        return str(own(int(context_tokens)))
    return _sustained_prefill_layout(context_tokens)


_DENSE_AUTO_ANNOUNCED: Any = False


def _memory_budget_env_bytes() -> int:
    """MTPLX_MEMORY_BUDGET as plain bytes; 0 when unset/unparseable.

    The server normalizes the flag to plain bytes before generation runs;
    the suffix forms (48G / 48GiB) exist for direct env users.
    """
    raw = (os.environ.get("MTPLX_MEMORY_BUDGET") or "").strip()
    if not raw:
        return 0
    text = raw.lower().removesuffix("ib").removesuffix("b")
    scale = 1
    if text and text[-1] in "kmgt":
        scale = {"k": 1024, "m": 1024**2, "g": 1024**3, "t": 1024**4}[text[-1]]
        text = text[:-1]
    try:
        value = int(float(text) * scale)
    except ValueError:
        return 0
    return value if value > 0 else 0


def _dense_decode_max_context() -> int:
    """Context ceiling for the contiguous-dense-decode layout (tokens).

    Past it the auto layout repages decode to the paged cache class, whose
    verify path cannot use the packed fast lane — the 147.4k decode cliff
    (MEASUREMENTS 2026-08-26 07:58: 12.0 -> 16.3/18.4 tok/s once decode
    stays dense). The 131072 literal is NOT a kernel envelope; it is a
    memory-budget guess from the v0.2 QA pass. "auto" replaces the guess
    with the actual budget: the dense KV slab for one request must fit in a
    bounded slice of machine RAM. Adoption of "auto" as the shipped default
    is a profile decision, not this helper's.
    """
    raw = (
        os.environ.get("MTPLX_SUSTAINED_DENSE_DECODE_MAX_CONTEXT") or ""
    ).strip().lower()
    if raw == "auto":
        # Dense KV bytes per token of context: the operator's env, else the
        # value the loader derived from the served model's config.json
        # (runtime.load exports it; Flash-Next is 24,576), else 65536, the
        # Qwen3.8-27B truth (16 full-attn layers x K+V x 4 kv heads x D256
        # x bf16). Before 2.12.0 nothing set the env, so every model was
        # budgeted with the 27B's geometry.
        operator_bytes = _env_int("MTPLX_DENSE_KV_BYTES_PER_TOKEN", 0)
        derived_bytes = _env_int("MTPLX_DENSE_KV_BYTES_PER_TOKEN_DERIVED", 0)
        bytes_per_token = max(1, operator_bytes or derived_bytes or 65536)
        ram_fraction = max(
            1, min(50, _env_int("MTPLX_DENSE_DECODE_RAM_PERCENT", 15))
        )
        try:
            total_ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError, AttributeError):
            return 131072
        # --memory-budget scales the whole cache stack down with one knob
        # (its documented contract); without this line a 48G seat simulated
        # on a 128G box would keep the 128G dense ceiling and the
        # simulation would not match a real 48G Mac.
        budget = _memory_budget_env_bytes()
        if budget > 0:
            total_ram = min(total_ram, budget)
        budget_tokens = int(total_ram * ram_fraction / 100) // bytes_per_token
        window = _env_int("MTPLX_CONTEXT_WINDOW_TOKENS", 0)
        if window > 0:
            budget_tokens = min(budget_tokens, window)
        # The speed floor (never slower than the shipped 131072 literal)
        # holds while its dense slab is affordable: a quarter of RAM. Every
        # seat from 32 GB up keeps it on the 27B geometry (8 GiB slab);
        # a 16 or 24 GB seat loses it, so an overcommitted explicit window
        # there no longer pins an 8 GiB dense slab the machine cannot hold.
        floor_tokens = min(131072, int(total_ram * 25 / 100) // bytes_per_token)
        resolved = max(floor_tokens, budget_tokens)
        # Announce once, with the source of the geometry: a model whose
        # config.json does not describe its attention falls back to the
        # 65536 Qwen3.8 default, and this line is how a wrong-geometry
        # day-0 shows itself in the serve log instead of as a silent OOM or
        # a silently conservative ceiling.
        # Keyed by the geometry source: the server asks once before the
        # model load (no derived geometry yet) and again after it, and the
        # second answer is the one the process serves with.
        global _DENSE_AUTO_ANNOUNCED
        announce_key = (bytes_per_token, operator_bytes > 0, derived_bytes > 0)
        if _DENSE_AUTO_ANNOUNCED != announce_key:
            _DENSE_AUTO_ANNOUNCED = announce_key
            try:
                print(
                    "[mtplx] dense-decode ceiling auto: "
                    f"{resolved} tokens ({ram_fraction}% RAM over "
                    f"{bytes_per_token} B/token"
                    f"{', operator env' if operator_bytes > 0 else ', from the model config' if derived_bytes > 0 else ' — MODEL DEFAULT, set MTPLX_DENSE_KV_BYTES_PER_TOKEN for non-Qwen3.8 geometry'})",
                    flush=True,
                )
            except Exception:
                pass
        return resolved
    if raw:
        try:
            return int(raw)
        except ValueError:
            return 131072
    return 131072


def _defer_verify_hidden_eval_enabled() -> bool:
    raw = (os.environ.get("MTPLX_DEFER_VERIFY_HIDDEN_EVAL") or "").strip().lower()
    if raw == "auto":
        context_tokens = current_prefill_context_tokens(0)
        dense_max = _dense_decode_max_context()
        return context_tokens > 0 and context_tokens <= dense_max
    return _env_truthy("MTPLX_DEFER_VERIFY_HIDDEN_EVAL")


def _verify_hidden_mode() -> str:
    raw = (
        (os.environ.get("MTPLX_VERIFY_HIDDEN_MODE") or "default")
        .strip()
        .lower()
        .replace("-", "_")
    )
    return raw or "default"


def _clear_cache_every() -> int:
    raw = (os.environ.get("MTPLX_CLEAR_CACHE_EVERY") or "auto").strip().lower()
    if raw == "auto":
        context_tokens = current_prefill_context_tokens(0)
        # Lowered default 98304 -> 16384 so clear_cache fires for the typical
        # opencode subagent context regime (16-40K) where wired-memory pressure
        # has been observed in practice. The previous threshold only kicked in
        # past 96K, well above the crash zone.
        threshold = _env_int("MTPLX_CLEAR_CACHE_EVERY_CONTEXT_THRESHOLD", 16384)
        if context_tokens >= threshold and _contiguous_dense_decode_prefill_enabled():
            # Default 16 tokens was per-step aggressive (sync barrier every
            # tick). 256 amortized it; 1024 (2026-07-16) removes the remaining
            # -3.8% decode tax on 512-token generations at 33k ctx while
            # marathon responses still get periodic allocator bounding.
            return max(0, _env_int("MTPLX_CLEAR_CACHE_EVERY_LONG_CONTEXT", 1024))
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _contiguous_then_repage_prefill_enabled() -> bool:
    return _sustained_prefill_layout() == "contiguous_then_repage"


def _contiguous_dense_decode_prefill_enabled() -> bool:
    return _sustained_prefill_layout() == "contiguous_dense_decode"


def _contiguous_prefill_cache_layout_enabled() -> bool:
    return (
        _contiguous_then_repage_prefill_enabled()
        or _contiguous_dense_decode_prefill_enabled()
    )


@contextmanager
def _target_prefill_cache_layout_scope():
    if not _contiguous_prefill_cache_layout_enabled():
        yield
        return
    keys = (
        "MTPLX_VLLM_METAL_PAGED_ATTN",
        "MTPLX_OWNED_ATTN_KV",
        "MTPLX_BLOCK_OWNED_ATTN_KV",
    )
    saved = {key: os.environ.get(key) for key in keys}
    os.environ["MTPLX_VLLM_METAL_PAGED_ATTN"] = "0"
    os.environ["MTPLX_OWNED_ATTN_KV"] = "0"
    os.environ["MTPLX_BLOCK_OWNED_ATTN_KV"] = "0"
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _make_target_prefill_cache(rt: MTPLXRuntime):
    with _target_prefill_cache_layout_scope():
        return rt.make_cache()


def _maybe_repage_target_prefill_cache(rt: MTPLXRuntime, cache: Any) -> float:
    if not _contiguous_then_repage_prefill_enabled():
        return 0.0

    started = time.perf_counter()
    if not rt.repage_target_prefill_cache(cache):
        return 0.0
    _eval_cache_roots(cache)
    return time.perf_counter() - started


def _session_restore_cache_factory(rt: MTPLXRuntime) -> Callable[[], Any] | None:
    if not _contiguous_prefill_cache_layout_enabled():
        return None
    return lambda: _make_target_prefill_cache(rt)


def _session_live_frontier_reference_restore_enabled() -> bool:
    """Whether an exact restore under a prefill cache layout takes the lease.

    On by default, for every client: a follow-up that extends its
    conversation's banked state takes that state's live cache in place, as
    the near-prefix lane does, instead of a copy of the whole conversation
    in the prefill layout (4.24 GB at 131K on Flash-Next) beside the lease
    it was copied from. The admission already prices an owned lease as
    free, so a copy here was memory nothing accounted for. Clone stays the
    fallback (no live cache, another session's lease) and what an explicit
    clone request gets. Until 12 November only the coding-agent launch
    lane set this; bare ``mtplx serve`` copied. Either variable set to 0
    restores the copy.
    """

    for name in (
        "MTPLX_SESSION_LIVE_FRONTIER_REFERENCE_RESTORE",
        "MTPLX_OPENCODE_TOOL_HISTORY_LIVE_FRONTIER",
    ):
        if name in os.environ:
            return _env_truthy(name)
    return True


def _eval_cache_roots(cache: Any) -> None:
    arrays = _tree_mx_arrays(cache)
    if not arrays:
        return
    deduped: list[mx.array] = []
    seen: set[int] = set()
    for array in arrays:
        ident = id(array)
        if ident in seen:
            continue
        seen.add(ident)
        deduped.append(array)
    if deduped:
        _eval(*deduped, _caller_depth=2)


def _eval_verify_outputs(
    verify_logits: mx.array, verify_hidden: mx.array, captures: Any | None = None
) -> dict[str, float]:
    # Keep capture tensors lazy; commit_captured_prefix materializes only the selected prefix slice.
    timings = {
        "verify_logits_eval_time_s": 0.0,
        "verify_hidden_eval_time_s": 0.0,
        "verify_joint_eval_time_s": 0.0,
    }
    if _env_truthy("MTPLX_LAZY_VERIFY_LOGITS"):
        started = time.perf_counter()
        _eval(verify_hidden, _caller_depth=2)
        timings["verify_hidden_eval_time_s"] += time.perf_counter() - started
        return timings
    if _env_truthy("MTPLX_SPLIT_VERIFY_EVAL"):
        started = time.perf_counter()
        _eval(verify_logits, _caller_depth=2)
        timings["verify_logits_eval_time_s"] += time.perf_counter() - started
        started = time.perf_counter()
        _eval(verify_hidden, _caller_depth=2)
        timings["verify_hidden_eval_time_s"] += time.perf_counter() - started
        return timings
    started = time.perf_counter()
    _eval(verify_logits, verify_hidden, _caller_depth=2)
    timings["verify_joint_eval_time_s"] += time.perf_counter() - started
    return timings


def _tree_nbytes(value: Any, seen: set[int] | None = None) -> int:
    """Best-effort recursive byte count for MLX/NumPy array trees."""
    if value is None:
        return 0
    if seen is None:
        seen = set()
    value_id = id(value)
    if value_id in seen:
        return 0
    seen.add(value_id)
    if isinstance(value, mx.array):
        return int(value.nbytes)
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, (str, bytes, bytearray, int, float, bool)):
        return 0
    if isinstance(value, dict):
        return sum(_tree_nbytes(item, seen) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return sum(_tree_nbytes(item, seen) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return sum(
            _tree_nbytes(getattr(value, item.name), seen) for item in fields(value)
        )
    attrs = getattr(value, "__dict__", None)
    if isinstance(attrs, dict):
        return sum(_tree_nbytes(item, seen) for item in attrs.values())
    return 0


def _history_state_arrays(value: Any, seen: set[int] | None = None) -> list[mx.array]:
    """Every array a draft history cache holds, less its undo rows.

    A tensor-offset entry's ``rollback_state`` is the undo record of its last
    write, replaced every round. After a compiled draft core's trace it can
    hold the trace's placeholders, arrays with no data and no primitive that
    nothing reads and nothing can evaluate, so it stays out. Everything else
    is walked the way ``_tree_mx_arrays`` walks it, and no array is created.
    """

    if seen is None:
        seen = set()
    if value is None or id(value) in seen:
        return []
    seen.add(id(value))
    if isinstance(value, mx.array):
        return [value]
    if isinstance(value, (list, tuple)):
        items = value
    elif isinstance(value, dict):
        items = value.values()
    else:
        attrs = getattr(value, "__dict__", None)
        if not isinstance(attrs, dict):
            return []
        items = [item for name, item in attrs.items() if name != "rollback_state"]
    arrays: list[mx.array] = []
    for item in items:
        arrays.extend(_history_state_arrays(item, seen))
    return arrays


def _tree_mx_arrays(value: Any, seen: set[int] | None = None) -> list[mx.array]:
    if value is None:
        return []
    if seen is None:
        seen = set()
    value_id = id(value)
    if value_id in seen:
        return []
    seen.add(value_id)
    if isinstance(value, mx.array):
        return [value]
    if isinstance(value, np.ndarray):
        return []
    if isinstance(value, (str, bytes, bytearray, int, float, bool)):
        return []
    if isinstance(value, dict):
        arrays: list[mx.array] = []
        for item in value.values():
            arrays.extend(_tree_mx_arrays(item, seen))
        return arrays
    if isinstance(value, (list, tuple, set)):
        arrays = []
        for item in value:
            arrays.extend(_tree_mx_arrays(item, seen))
        return arrays
    if is_dataclass(value) and not isinstance(value, type):
        arrays = []
        for item in fields(value):
            arrays.extend(_tree_mx_arrays(getattr(value, item.name), seen))
        return arrays
    attrs = getattr(value, "__dict__", None)
    if isinstance(attrs, dict):
        arrays = []
        for item in attrs.values():
            arrays.extend(_tree_mx_arrays(item, seen))
        return arrays
    return []


def _mlx_memory_stats() -> dict[str, int]:
    return {
        "active_memory_bytes": int(mx.get_active_memory()),
        "peak_memory_bytes": int(mx.get_peak_memory()),
        "cache_memory_bytes": int(mx.get_cache_memory()),
    }


# Live decode telemetry slot: the server installs a per-request publisher
# (flight recorder) before dispatching a generation on the model-owner thread
# and clears it after. _DecodeTrace captures the slot at construction and
# publishes by-depth acceptance totals at most once per second, riding the
# interval machinery it already has — accepted-by-depth is otherwise invisible
# until the final receipt. Single writer (owner thread), tear-tolerant readers,
# no lock: the progress_heartbeat precedent.
_LIVE_DECODE_SINK: Callable[[dict[str, Any]], None] | None = None


def set_live_decode_sink(sink: Callable[[dict[str, Any]], None] | None) -> None:
    global _LIVE_DECODE_SINK
    _LIVE_DECODE_SINK = sink


class _DecodeTrace:
    def __init__(
        self,
        *,
        prompt_tokens: int,
        max_tokens: int,
        speculative_depth: int,
        sampler: SamplerConfig,
        verify_strategy: str,
        verify_core: str,
        mtp_history_policy: str,
        mtp_cache_policy: str,
        trace_label: str | None,
        trace_metadata: dict[str, Any] | None,
    ) -> None:
        trace_path = os.environ.get("MTPLX_DECODE_TRACE_JSONL")
        self.enabled = bool(trace_path)
        self.path = Path(trace_path).expanduser() if trace_path else None
        self.interval_s = max(
            0.1,
            float(os.environ.get("MTPLX_DECODE_TRACE_INTERVAL_S") or 1.0),
        )
        self.run_id = f"{int(time.time() * 1000)}-{os.getpid()}-{id(self):x}"
        self.label = trace_label or os.environ.get("MTPLX_DECODE_TRACE_LABEL") or None
        self.metadata = dict(trace_metadata or {})
        self.prompt_tokens = int(prompt_tokens)
        self.max_tokens = int(max_tokens)
        self.speculative_depth = int(speculative_depth)
        self.sampler = sampler
        self.verify_strategy = verify_strategy
        self.verify_core = verify_core
        self.mtp_history_policy = mtp_history_policy
        self.mtp_cache_policy = mtp_cache_policy
        self.started_s = time.perf_counter()
        self.last_emit_s = self.started_s
        self.live_sink = _LIVE_DECODE_SINK
        self._last_live_s = 0.0
        self.bucket_index = 0
        self.last_totals: dict[str, Any] = {
            "generated_tokens": 0,
            "accepted_drafts": 0,
            "rejected_drafts": 0,
            "drafted_tokens": 0,
            "verify_calls": 0,
            "correction_tokens": 0,
            "bonus_tokens": 0,
            "verify_time_s": 0.0,
            "verify_forward_time_s": 0.0,
            "verify_eval_time_s": 0.0,
            "verify_logits_eval_time_s": 0.0,
            "verify_hidden_eval_time_s": 0.0,
            "verify_joint_eval_time_s": 0.0,
            "verify_target_distribution_time_s": 0.0,
            "target_distribution_materialized_rows": 0,
            "target_distribution_materialized_windows": 0,
            "lazy_bonus_verify_calls": 0,
            "lazy_bonus_commit_time_s": 0.0,
            "verify_eval_unattributed_time_s": 0.0,
            "draft_time_s": 0.0,
            "accept_time_s": 0.0,
            "repair_time_s": 0.0,
            "commit_time_s": 0.0,
            "capture_commit_time_s": 0.0,
            "snapshot_time_s": 0.0,
            "bonus_time_s": 0.0,
            "verify_output_nbytes": 0,
            "draft_output_nbytes": 0,
            "mtp_history_append_nbytes": 0,
            "clear_cache_events": 0,
            "clear_cache_time_s": 0.0,
            "trunk_cache_materialize_events": 0,
            "trunk_cache_materialize_time_s": 0.0,
            "dirty_detach_events": 0,
            "dirty_detach_time_s": 0.0,
            "dirty_detach_arrays": 0,
            "dirty_detach_bytes": 0,
            "live_output_detach_events": 0,
            "live_output_detach_time_s": 0.0,
            "live_output_detach_arrays": 0,
            "live_output_detach_bytes": 0,
            "state_rebase_events": 0,
            "state_rebase_time_s": 0.0,
            "state_root_eval_events": 0,
            "state_root_eval_time_s": 0.0,
            "state_root_eval_arrays": 0,
            "trace_accounting_time_s": 0.0,
            "accepted_by_depth": [0 for _ in range(speculative_depth)],
            "drafted_by_depth": [0 for _ in range(speculative_depth)],
            "accept_probability_sum_by_depth": [0.0 for _ in range(speculative_depth)],
            "draft_confidence_width_stops": 0,
            "draft_confidence_sum_by_depth": [0.0 for _ in range(speculative_depth)],
            "draft_confidence_count_by_depth": [0 for _ in range(speculative_depth)],
            "draft_confidence_accepted_sum_by_depth": [
                0.0 for _ in range(speculative_depth)
            ],
            "draft_confidence_accepted_count_by_depth": [
                0 for _ in range(speculative_depth)
            ],
            "draft_confidence_rejected_sum_by_depth": [
                0.0 for _ in range(speculative_depth)
            ],
            "draft_confidence_rejected_count_by_depth": [
                0 for _ in range(speculative_depth)
            ],
            "draft_confidence_accepted_hist_flat": [
                0 for _ in range(speculative_depth * 10)
            ],
            "draft_confidence_rejected_hist_flat": [
                0 for _ in range(speculative_depth * 10)
            ],
        }
        if self.enabled and self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def _delta(self, totals: dict[str, Any], key: str) -> Any:
        # Lanes maintain different counter sets (AR omits MTP-only keys);
        # a counter absent on either side is a zero delta, not an error.
        value = totals.get(key)
        previous = self.last_totals.get(key)
        if value is None:
            value = previous if previous is not None else 0
        if previous is None:
            previous = [0.0] * len(value) if isinstance(value, list) else 0
        if isinstance(value, list):
            return [(float(item) - float(prev)) for item, prev in zip(value, previous)]
        return value - previous

    def maybe_emit(
        self,
        *,
        force: bool,
        final: bool,
        totals: dict[str, Any],
        cache: Any,
        mtp_cache: Any,
        mtp_history_materialize_every: int,
        mtp_history_materialize_events: int,
    ) -> None:
        sink = self.live_sink
        if sink is not None:
            now_live = time.perf_counter()
            if force or final or now_live - self._last_live_s >= 1.0:
                self._last_live_s = now_live
                try:
                    sink(
                        {
                            "generated_tokens": totals.get("generated_tokens"),
                            "accepted_by_depth": list(
                                totals.get("accepted_by_depth") or []
                            ),
                            "drafted_by_depth": list(
                                totals.get("drafted_by_depth") or []
                            ),
                            "verify_calls": totals.get("verify_calls"),
                            "verify_time_s": totals.get("verify_time_s"),
                            "verify_forward_time_s": totals.get("verify_forward_time_s"),
                            "verify_logits_eval_time_s": totals.get("verify_logits_eval_time_s"),
                            "verify_hidden_eval_time_s": totals.get("verify_hidden_eval_time_s"),
                            "verify_target_distribution_time_s": totals.get("verify_target_distribution_time_s"),
                            "verify_eval_unattributed_time_s": totals.get("verify_eval_unattributed_time_s"),
                            "draft_time_s": totals.get("draft_time_s"),
                            "accept_time_s": totals.get("accept_time_s"),
                            "commit_time_s": totals.get("commit_time_s"),
                            "repair_time_s": totals.get("repair_time_s"),
                            "snapshot_time_s": totals.get("snapshot_time_s"),
                            "bonus_time_s": totals.get("bonus_time_s"),
                            "capture_commit_time_s": totals.get("capture_commit_time_s"),
                            "verify_route": totals.get("verify_route"),
                            "compiled_verify_calls": totals.get("compiled_verify_calls"),
                            "eager_verify_calls": totals.get("eager_verify_calls"),
                            # Host allocator counters only: no mx.eval or GPU
                            # synchronization on this existing ~1 Hz hook.
                            "active_memory_bytes": mx.get_active_memory(),
                            "cache_memory_bytes": mx.get_cache_memory(),
                            "peak_memory_bytes": mx.get_peak_memory(),
                        }
                    )
                except Exception:
                    # A broken sink must never touch decode again this request.
                    self.live_sink = None
        if not self.enabled or self.path is None:
            return
        now = time.perf_counter()
        if not force and now - self.last_emit_s < self.interval_s:
            return
        elapsed_s = max(0.0, now - self.last_emit_s)
        generated_delta = int(self._delta(totals, "generated_tokens"))
        drafted_by_depth_delta = [
            int(item) for item in self._delta(totals, "drafted_by_depth")
        ]
        accepted_by_depth_delta = [
            int(item) for item in self._delta(totals, "accepted_by_depth")
        ]
        accept_probability_sum_delta = [
            float(item)
            for item in self._delta(totals, "accept_probability_sum_by_depth")
        ]
        acceptance_rate_by_depth_delta = [
            (float(accepted) / int(drafted) if drafted else None)
            for accepted, drafted in zip(
                accepted_by_depth_delta, drafted_by_depth_delta
            )
        ]
        mean_accept_probability_by_depth_delta = [
            (float(total) / int(drafted) if drafted else None)
            for total, drafted in zip(
                accept_probability_sum_delta, drafted_by_depth_delta
            )
        ]

        def _conf_pair(kind: str) -> tuple[list[float], list[int], list[float | None]]:
            # A lane that never carried these keys (AR after last_totals was
            # re-snapshotted from its own totals) gets scalar-zero deltas
            # from _delta; the tolerant shape for a by-depth counter is [].
            raw_sums = self._delta(totals, f"draft_confidence_{kind}sum_by_depth")
            raw_counts = self._delta(
                totals, f"draft_confidence_{kind}count_by_depth"
            )
            sums = [
                float(item)
                for item in (raw_sums if isinstance(raw_sums, list) else [])
            ]
            counts = [
                int(item)
                for item in (raw_counts if isinstance(raw_counts, list) else [])
            ]
            means = [
                (s / c if c else None) for s, c in zip(sums, counts)
            ]
            return sums, counts, means

        (
            _conf_sum_unused,
            draft_confidence_count_delta,
            draft_confidence_mean_delta,
        ) = _conf_pair("")
        (
            _conf_accepted_sum_unused,
            draft_confidence_accepted_count_delta,
            draft_confidence_accepted_mean_delta,
        ) = _conf_pair("accepted_")
        (
            _conf_rejected_sum_unused,
            draft_confidence_rejected_count_delta,
            draft_confidence_rejected_mean_delta,
        ) = _conf_pair("rejected_")
        draft_confidence_width_stops_delta = int(
            self._delta(totals, "draft_confidence_width_stops")
        )

        def _hist_delta(key: str) -> list[int]:
            raw = self._delta(totals, key)
            return [int(item) for item in (raw if isinstance(raw, list) else [])]

        draft_confidence_accepted_hist_delta = _hist_delta(
            "draft_confidence_accepted_hist_flat"
        )
        draft_confidence_rejected_hist_delta = _hist_delta(
            "draft_confidence_rejected_hist_flat"
        )
        verify_calls_delta = int(self._delta(totals, "verify_calls"))
        accepted_drafts_delta = int(self._delta(totals, "accepted_drafts"))
        drafted_tokens_delta = int(self._delta(totals, "drafted_tokens"))
        verify_time_delta = float(self._delta(totals, "verify_time_s"))
        verify_forward_time_delta = float(self._delta(totals, "verify_forward_time_s"))
        verify_eval_time_delta = float(self._delta(totals, "verify_eval_time_s"))
        verify_logits_eval_time_delta = float(
            self._delta(totals, "verify_logits_eval_time_s")
        )
        verify_hidden_eval_time_delta = float(
            self._delta(totals, "verify_hidden_eval_time_s")
        )
        verify_joint_eval_time_delta = float(
            self._delta(totals, "verify_joint_eval_time_s")
        )
        verify_target_distribution_time_delta = float(
            self._delta(totals, "verify_target_distribution_time_s")
        )
        target_distribution_rows_delta = int(
            self._delta(totals, "target_distribution_materialized_rows")
        )
        target_distribution_windows_delta = int(
            self._delta(totals, "target_distribution_materialized_windows")
        )
        lazy_bonus_verify_calls_delta = int(
            self._delta(totals, "lazy_bonus_verify_calls")
        )
        lazy_bonus_commit_time_delta = float(
            self._delta(totals, "lazy_bonus_commit_time_s")
        )
        verify_eval_unattributed_time_delta = float(
            self._delta(totals, "verify_eval_unattributed_time_s")
        )
        draft_time_delta = float(self._delta(totals, "draft_time_s"))
        clear_cache_events_delta = int(self._delta(totals, "clear_cache_events"))
        clear_cache_time_delta = float(self._delta(totals, "clear_cache_time_s"))
        trunk_cache_materialize_events_delta = int(
            self._delta(totals, "trunk_cache_materialize_events")
        )
        trunk_cache_materialize_time_delta = float(
            self._delta(totals, "trunk_cache_materialize_time_s")
        )
        dirty_detach_events_delta = int(self._delta(totals, "dirty_detach_events"))
        dirty_detach_time_delta = float(self._delta(totals, "dirty_detach_time_s"))
        dirty_detach_arrays_delta = int(self._delta(totals, "dirty_detach_arrays"))
        dirty_detach_bytes_delta = int(self._delta(totals, "dirty_detach_bytes"))
        live_output_detach_events_delta = int(
            self._delta(totals, "live_output_detach_events")
        )
        live_output_detach_time_delta = float(
            self._delta(totals, "live_output_detach_time_s")
        )
        live_output_detach_arrays_delta = int(
            self._delta(totals, "live_output_detach_arrays")
        )
        live_output_detach_bytes_delta = int(
            self._delta(totals, "live_output_detach_bytes")
        )
        state_rebase_events_delta = int(self._delta(totals, "state_rebase_events"))
        state_rebase_time_delta = float(self._delta(totals, "state_rebase_time_s"))
        state_root_eval_events_delta = int(
            self._delta(totals, "state_root_eval_events")
        )
        state_root_eval_time_delta = float(
            self._delta(totals, "state_root_eval_time_s")
        )
        state_root_eval_arrays_delta = int(
            self._delta(totals, "state_root_eval_arrays")
        )
        trace_accounting_time_delta = float(
            self._delta(totals, "trace_accounting_time_s")
        )
        bytes_delta = {
            "verify_output_nbytes_delta": int(
                self._delta(totals, "verify_output_nbytes")
            ),
            "draft_output_nbytes_delta": int(
                self._delta(totals, "draft_output_nbytes")
            ),
            "mtp_history_append_nbytes_delta": int(
                self._delta(totals, "mtp_history_append_nbytes")
            ),
        }
        materialized_nbytes = sum(bytes_delta.values())
        row = {
            "event": "decode_trace_bucket",
            "run_id": self.run_id,
            "label": self.label,
            "bucket_index": self.bucket_index,
            "final": bool(final),
            "t_start_s": self.last_emit_s - self.started_s,
            "t_end_s": now - self.started_s,
            "elapsed_s": elapsed_s,
            "prompt_tokens": self.prompt_tokens,
            "max_tokens": self.max_tokens,
            "generated_tokens_total": int(totals["generated_tokens"]),
            "generated_tokens_delta": generated_delta,
            "tok_s_delta": generated_delta / elapsed_s if elapsed_s > 0 else None,
            "context_len": self.prompt_tokens + int(totals["generated_tokens"]),
            "speculative_depth": self.speculative_depth,
            "verify_calls_total": int(totals["verify_calls"]),
            "verify_calls_delta": verify_calls_delta,
            "accepted_drafts_total": int(totals["accepted_drafts"]),
            "accepted_drafts_delta": accepted_drafts_delta,
            "drafted_tokens_total": int(totals["drafted_tokens"]),
            "drafted_tokens_delta": drafted_tokens_delta,
            "accepted_per_verify_delta": (
                accepted_drafts_delta / verify_calls_delta
                if verify_calls_delta
                else None
            ),
            "draft_acceptance_rate_delta": (
                accepted_drafts_delta / drafted_tokens_delta
                if drafted_tokens_delta
                else None
            ),
            "accepted_by_depth_total": [
                int(item) for item in totals["accepted_by_depth"]
            ],
            "accepted_by_depth_delta": accepted_by_depth_delta,
            "drafted_by_depth_total": [
                int(item) for item in totals["drafted_by_depth"]
            ],
            "drafted_by_depth_delta": drafted_by_depth_delta,
            "acceptance_rate_by_depth_delta": acceptance_rate_by_depth_delta,
            "mean_accept_probability_by_depth_delta": mean_accept_probability_by_depth_delta,
            "draft_confidence_width_stops_delta": draft_confidence_width_stops_delta,
            "draft_confidence_count_by_depth_delta": draft_confidence_count_delta,
            "draft_confidence_mean_by_depth_delta": draft_confidence_mean_delta,
            "draft_confidence_accepted_count_by_depth_delta": (
                draft_confidence_accepted_count_delta
            ),
            "draft_confidence_accepted_mean_by_depth_delta": (
                draft_confidence_accepted_mean_delta
            ),
            "draft_confidence_rejected_count_by_depth_delta": (
                draft_confidence_rejected_count_delta
            ),
            "draft_confidence_rejected_mean_by_depth_delta": (
                draft_confidence_rejected_mean_delta
            ),
            "draft_confidence_accepted_hist_flat_delta": (
                draft_confidence_accepted_hist_delta
            ),
            "draft_confidence_rejected_hist_flat_delta": (
                draft_confidence_rejected_hist_delta
            ),
            "rejected_drafts_delta": int(self._delta(totals, "rejected_drafts")),
            "correction_tokens_delta": int(self._delta(totals, "correction_tokens")),
            "bonus_tokens_delta": int(self._delta(totals, "bonus_tokens")),
            "verify_time_s_delta": verify_time_delta,
            "verify_forward_time_s_delta": verify_forward_time_delta,
            "verify_eval_time_s_delta": verify_eval_time_delta,
            "verify_logits_eval_time_s_delta": verify_logits_eval_time_delta,
            "verify_hidden_eval_time_s_delta": verify_hidden_eval_time_delta,
            "verify_joint_eval_time_s_delta": verify_joint_eval_time_delta,
            "verify_target_distribution_time_s_delta": verify_target_distribution_time_delta,
            "target_distribution_materialized_rows_delta": target_distribution_rows_delta,
            "target_distribution_materialized_windows_delta": target_distribution_windows_delta,
            "target_distribution_rows_per_window_delta": (
                target_distribution_rows_delta / target_distribution_windows_delta
                if target_distribution_windows_delta
                else None
            ),
            "verify_target_distribution_ms_per_row_delta": (
                1000.0
                * verify_target_distribution_time_delta
                / target_distribution_rows_delta
                if target_distribution_rows_delta
                else None
            ),
            "lazy_bonus_verify_calls_delta": lazy_bonus_verify_calls_delta,
            "lazy_bonus_commit_time_s_delta": lazy_bonus_commit_time_delta,
            "lazy_bonus_commit_ms_per_call_delta": (
                1000.0 * lazy_bonus_commit_time_delta / lazy_bonus_verify_calls_delta
                if lazy_bonus_verify_calls_delta
                else None
            ),
            "verify_eval_unattributed_time_s_delta": verify_eval_unattributed_time_delta,
            "draft_time_s_delta": draft_time_delta,
            "accept_time_s_delta": float(self._delta(totals, "accept_time_s")),
            "repair_time_s_delta": float(self._delta(totals, "repair_time_s")),
            "commit_time_s_delta": float(self._delta(totals, "commit_time_s")),
            "capture_commit_time_s_delta": float(
                self._delta(totals, "capture_commit_time_s")
            ),
            "snapshot_time_s_delta": float(self._delta(totals, "snapshot_time_s")),
            "bonus_time_s_delta": float(self._delta(totals, "bonus_time_s")),
            "verify_ms_per_call_delta": (
                1000.0 * verify_time_delta / verify_calls_delta
                if verify_calls_delta
                else None
            ),
            "verify_forward_ms_per_call_delta": (
                1000.0 * verify_forward_time_delta / verify_calls_delta
                if verify_calls_delta
                else None
            ),
            "verify_eval_ms_per_call_delta": (
                1000.0 * verify_eval_time_delta / verify_calls_delta
                if verify_calls_delta
                else None
            ),
            "verify_logits_eval_ms_per_call_delta": (
                1000.0 * verify_logits_eval_time_delta / verify_calls_delta
                if verify_calls_delta
                else None
            ),
            "verify_hidden_eval_ms_per_call_delta": (
                1000.0 * verify_hidden_eval_time_delta / verify_calls_delta
                if verify_calls_delta
                else None
            ),
            "verify_joint_eval_ms_per_call_delta": (
                1000.0 * verify_joint_eval_time_delta / verify_calls_delta
                if verify_calls_delta
                else None
            ),
            "verify_target_distribution_ms_per_call_delta": (
                1000.0 * verify_target_distribution_time_delta / verify_calls_delta
                if verify_calls_delta
                else None
            ),
            "verify_eval_unattributed_ms_per_call_delta": (
                1000.0 * verify_eval_unattributed_time_delta / verify_calls_delta
                if verify_calls_delta
                else None
            ),
            "draft_ms_per_token_delta": (
                1000.0 * draft_time_delta / drafted_tokens_delta
                if drafted_tokens_delta
                else None
            ),
            **bytes_delta,
            "estimated_materialized_nbytes_delta": materialized_nbytes,
            "estimated_materialized_gib_s": (
                (materialized_nbytes / (1024**3)) / elapsed_s if elapsed_s > 0 else None
            ),
            "cache_state_nbytes": _tree_nbytes(cache),
            "mtp_cache_state_nbytes": _tree_nbytes(mtp_cache),
            "mlx_memory": _mlx_memory_stats(),
            "lazy_verify_logits": _env_truthy("MTPLX_LAZY_VERIFY_LOGITS"),
            "defer_verify_hidden_eval": _defer_verify_hidden_eval_enabled(),
            "verify_hidden_mode": _verify_hidden_mode(),
            "split_verify_eval": _env_truthy("MTPLX_SPLIT_VERIFY_EVAL"),
            "lazy_mtp_history_append": _env_truthy("MTPLX_LAZY_MTP_HISTORY_APPEND"),
            "batch_target_arrays": _batch_target_arrays_enabled(),
            "drop_events": _env_truthy("MTPLX_DROP_EVENTS"),
            # Trio ports (#313/#315/#318): receipts prove which lane ran —
            # the #314 dead-switch antidote.
            "greedy_draft_chain": _env_enabled_default_on("MTPLX_GREEDY_DRAFT_CHAIN"),
            "batched_greedy_accept": _env_enabled_default_on("MTPLX_BATCHED_GREEDY_ACCEPT"),
            # Env resolution above; the per-request truth is the fence stamp —
            # a >fence prompt runs all three knobs OFF regardless of env.
            "greedy_trio_max_context": _trio_max_context(),
            "trio_context_ok": _paged_offsets_context_ok(),
            "skip_verify_snapshot": _skip_verify_snapshot(),
            "mtp_history_materialize_every": int(mtp_history_materialize_every),
            "mtp_history_materialize_events": int(mtp_history_materialize_events),
            "clear_cache_every": int(_clear_cache_every()),
            "clear_cache_events_total": int(totals["clear_cache_events"]),
            "clear_cache_events_delta": clear_cache_events_delta,
            "clear_cache_time_s_total": float(totals["clear_cache_time_s"]),
            "clear_cache_time_s_delta": clear_cache_time_delta,
            "trunk_cache_materialize_every": int(
                os.environ.get("MTPLX_TRUNK_CACHE_MATERIALIZE_EVERY") or 0
            ),
            "trunk_cache_materialize_events_total": int(
                totals["trunk_cache_materialize_events"]
            ),
            "trunk_cache_materialize_events_delta": trunk_cache_materialize_events_delta,
            "trunk_cache_materialize_time_s_total": float(
                totals["trunk_cache_materialize_time_s"]
            ),
            "trunk_cache_materialize_time_s_delta": trunk_cache_materialize_time_delta,
            "dirty_detach_components": os.environ.get("MTPLX_DETACH_COMPONENTS"),
            "dirty_detach_mode": os.environ.get("MTPLX_DETACH_MODE"),
            "dirty_detach_gdn_every": int(
                os.environ.get("MTPLX_DETACH_GDN_EVERY") or 0
            ),
            "dirty_detach_conv_every": int(
                os.environ.get("MTPLX_DETACH_CONV_EVERY") or 0
            ),
            "dirty_detach_attn_every": int(
                os.environ.get("MTPLX_DETACH_ATTN_EVERY") or 0
            ),
            "dirty_detach_events_total": int(totals["dirty_detach_events"]),
            "dirty_detach_events_delta": dirty_detach_events_delta,
            "dirty_detach_time_s_total": float(totals["dirty_detach_time_s"]),
            "dirty_detach_time_s_delta": dirty_detach_time_delta,
            "dirty_detach_arrays_total": int(totals["dirty_detach_arrays"]),
            "dirty_detach_arrays_delta": dirty_detach_arrays_delta,
            "dirty_detach_bytes_total": int(totals["dirty_detach_bytes"]),
            "dirty_detach_bytes_delta": dirty_detach_bytes_delta,
            "live_output_detach_enabled": bool(
                os.environ.get("MTPLX_DETACH_LIVE_OUTPUTS")
            ),
            "live_output_detach_mode": os.environ.get("MTPLX_DETACH_LIVE_OUTPUTS_MODE"),
            "live_output_detach_events_total": int(totals["live_output_detach_events"]),
            "live_output_detach_events_delta": live_output_detach_events_delta,
            "live_output_detach_time_s_total": float(
                totals["live_output_detach_time_s"]
            ),
            "live_output_detach_time_s_delta": live_output_detach_time_delta,
            "live_output_detach_arrays_total": int(totals["live_output_detach_arrays"]),
            "live_output_detach_arrays_delta": live_output_detach_arrays_delta,
            "live_output_detach_bytes_total": int(totals["live_output_detach_bytes"]),
            "live_output_detach_bytes_delta": live_output_detach_bytes_delta,
            "state_rebase_every": int(os.environ.get("MTPLX_STATE_REBASE_EVERY") or 0),
            "state_rebase_events_total": int(totals["state_rebase_events"]),
            "state_rebase_events_delta": state_rebase_events_delta,
            "state_rebase_time_s_total": float(totals["state_rebase_time_s"]),
            "state_rebase_time_s_delta": state_rebase_time_delta,
            "state_root_eval_enabled": bool(
                os.environ.get("MTPLX_EVAL_STATE_ROOTS_ON_COMMIT")
            ),
            "state_root_eval_include_mtp": bool(
                os.environ.get("MTPLX_EVAL_STATE_ROOTS_INCLUDE_MTP", "1")
                .strip()
                .lower()
                not in {"0", "false", "no", "off"}
            ),
            "state_root_eval_events_total": int(totals["state_root_eval_events"]),
            "state_root_eval_events_delta": state_root_eval_events_delta,
            "state_root_eval_time_s_total": float(totals["state_root_eval_time_s"]),
            "state_root_eval_time_s_delta": state_root_eval_time_delta,
            "state_root_eval_arrays_total": int(totals["state_root_eval_arrays"]),
            "state_root_eval_arrays_delta": state_root_eval_arrays_delta,
            "trace_accounting_time_s_total": float(totals["trace_accounting_time_s"]),
            "trace_accounting_time_s_delta": trace_accounting_time_delta,
            "verify_strategy": self.verify_strategy,
            "verify_core": self.verify_core,
            "mtp_history_policy": self.mtp_history_policy,
            "mtp_cache_policy": self.mtp_cache_policy,
            "sampler": {
                "temperature": float(self.sampler.temperature),
                "top_p": float(self.sampler.top_p),
                "top_k": int(self.sampler.top_k)
                if self.sampler.top_k is not None
                else None,
            },
            "metadata": self.metadata,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        self.bucket_index += 1
        self.last_emit_s = now
        self.last_totals = {
            key: (list(value) if isinstance(value, list) else value)
            for key, value in totals.items()
        }


_AR_FORWARD_PROFILE: Any = None


def _ar_forward_profiler(step: int) -> Any:
    """Diagnostic lane: MTPLX_AR_PROFILE_TOKENS=N cProfiles decode forwards
    for steps [8, 8+N) and dumps pstats to MTPLX_AR_PROFILE_PATH at the
    last profiled step. Off (None) unless the env is set; throughput
    measured with this enabled is not promotion evidence."""

    global _AR_FORWARD_PROFILE
    raw = os.environ.get("MTPLX_AR_PROFILE_TOKENS")
    if not raw:
        return None
    try:
        budget = int(raw)
    except ValueError:
        return None
    first, last = 8, 8 + budget
    if not first <= step < last:
        if step == last and _AR_FORWARD_PROFILE is not None:
            import pstats

            path = os.environ.get(
                "MTPLX_AR_PROFILE_PATH", "/tmp/mtplx-ar-forward.pstats"
            )
            pstats.Stats(_AR_FORWARD_PROFILE).dump_stats(path)
            _AR_FORWARD_PROFILE = None
        return None
    if _AR_FORWARD_PROFILE is None:
        import cProfile

        _AR_FORWARD_PROFILE = cProfile.Profile()
    return _AR_FORWARD_PROFILE


def _batch_target_distributions_enabled() -> bool:
    return os.environ.get("MTPLX_BATCH_TARGET_DISTS", "").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _batch_target_arrays_enabled() -> bool:
    return os.environ.get("MTPLX_BATCH_TARGET_ARRAYS", "").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _lazy_target_distributions_enabled() -> bool:
    return _env_truthy("MTPLX_LAZY_TARGET_DISTRIBUTIONS")


def _lazy_bonus_verify_enabled() -> bool:
    return _env_truthy("MTPLX_LAZY_BONUS_VERIFY")


def _lazy_bonus_verify_min_depth() -> int:
    raw = os.environ.get("MTPLX_LAZY_BONUS_VERIFY_MIN_DEPTH")
    if raw is None or raw.strip() == "":
        return 2
    try:
        return max(1, int(raw))
    except ValueError:
        return 2


def _omit_speculative_bonus_enabled() -> bool:
    return _env_truthy("MTPLX_OMIT_SPECULATIVE_BONUS")


#: Why the A3B compiled target-prefix route (installed for the batch
#: service, ``--scheduler-mode mtp_batch``) did not take a target-prefix
#: request, counted per process for /health; each request names its own
#: reason in the request log (``a3b_route_declined``).
_A3B_ROUTE_DECLINES: Counter = Counter()


def _a3b_route_decline_reason(
    rt: Any,
    *,
    target_prefix_verify: bool,
    constrained: bool,
    context_copy_takeover: bool,
    penalties: bool,
    image_grid_positions: bool,
) -> str | None:
    """The reason an installed A3B route did not take this request, or None
    (it took it, the request is not target-prefix, or no route is installed).
    The first reason that applies is the one named, in the guard's order."""

    if not target_prefix_verify or getattr(rt, "a3b_compiled_target_prefix_factory", None) is None:
        return None
    for reason, applies in (
        ("constrained_decoding", constrained),
        ("context_copy_takeover", context_copy_takeover),
        ("sampling_penalties", penalties),
        # The route's fixed caches carry no rotary delta (an image turn).
        ("image_grid_positions", image_grid_positions),
    ):
        if applies:
            _A3B_ROUTE_DECLINES[reason] += 1
            return reason
    return None


def a3b_route_decline_counts() -> dict[str, int]:
    """Requests the installed A3B route did not take, by reason (/health)."""

    return dict(_A3B_ROUTE_DECLINES)


# ---------------------------------------------------------------------------
# MTPLX v3 End-to-End Fast-Win & Opt-In S-Mode Helpers (Wave 3A-1)
# ---------------------------------------------------------------------------


def _compute_mode_label(mode: Any) -> str:
    """Canonical string label for a ComputeMode IntEnum."""
    from .engine.contracts import ComputeMode

    if mode == ComputeMode.SMODE_STANDARD:
        return "smode_std"
    if mode == ComputeMode.SMODE_EXTREME:
        return "smode_extreme"
    return "lossless"


def _resolve_v3_compute_mode(rt: MTPLXRuntime, compute_mode: Any = None):
    """Resolve ComputeMode with load-time immutability and ZERO mtplx.smode import in LOSSLESS."""
    from .engine.contracts import ComputeMode, parse_compute_mode

    runtime_mode_raw = getattr(rt, "compute_mode", None)
    runtime_mode = (
        parse_compute_mode(runtime_mode_raw)
        if runtime_mode_raw is not None
        else None
    )
    if compute_mode is not None:
        requested = parse_compute_mode(compute_mode)
        if runtime_mode is not None and requested != runtime_mode:
            raise RuntimeError(
                f"compute_mode is load-time immutable: runtime loaded as "
                f"{_compute_mode_label(runtime_mode)!r}, request asked for {_compute_mode_label(requested)!r}"
            )
        return requested
    if runtime_mode is not None:
        return runtime_mode
    env_mode = os.environ.get("MTPLX_COMPUTE_MODE")
    if env_mode:
        return parse_compute_mode(env_mode)
    return ComputeMode.LOSSLESS


def _v3_lookup_chain_enabled(*, verify_strategy: str | None = None) -> bool:
    """4-gram prompt & self-copy lookup chain is ON by default (Law 2).

    Kill switch: ``MTPLX_LOOKUP_CHAIN=0``.
    When ``MTPLX_LOOKUP_CHAIN`` is unset and ``MTPLX_CONTEXT_COPY=0`` (or
    ``MTPLX_CONTEXT_COPY_BATCHED=0`` on the batched lane) was set explicitly
    to isolate pure-MTP tests, honor that isolation cleanly.
    """
    raw = os.environ.get("MTPLX_LOOKUP_CHAIN")
    if raw is not None:
        return raw.strip().lower() not in {"0", "false", "no", "off", ""}
    cc_raw = os.environ.get("MTPLX_CONTEXT_COPY")
    if cc_raw is not None and cc_raw.strip().lower() in {"0", "false", "no", "off"}:
        return False
    if verify_strategy == "batched":
        cb_raw = os.environ.get("MTPLX_CONTEXT_COPY_BATCHED")
        if cb_raw is not None and cb_raw.strip().lower() in {"0", "false", "no", "off"}:
            return False
    return True


def _v3_lookup_chain_priority() -> bool:
    """True when ``MTPLX_LOOKUP_CHAIN=1`` explicitly prioritizes 4-gram lookup over 6-gram ccopy."""
    raw = os.environ.get("MTPLX_LOOKUP_CHAIN")
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}


def _v3_coarse_to_fine_enabled() -> bool:
    """Coarse-to-fine exact draft vocabulary readout is ON by default when budget allows (Law 2)."""
    return _env_enabled_default_on("MTPLX_COARSE_TO_FINE_DRAFT")


def _v3_moe_panel_fence_enabled() -> bool:
    """Cell-fenced pure-Metal affine panel MoE routing is ON by default (Law 2)."""
    return _env_enabled_default_on("MTPLX_V3_MOE_PANEL")


def _maybe_install_coarse_to_fine_draft_head(
    rt: MTPLXRuntime,
    *,
    sampler: SamplerConfig,
    draft_sampler: SamplerConfig,
) -> tuple[Any | None, dict[str, Any]]:
    """Attach CoarseToFineDraftLMHead onto Qwen/35B draft readout when budget allows (Law 2)."""
    if not _v3_coarse_to_fine_enabled():
        return None, {"installed": False, "reason": "env_disabled"}

    text = getattr(rt.model, "language_model", rt.model)
    explicit_force = os.environ.get("MTPLX_COARSE_TO_FINE_DRAFT", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if getattr(text, "_mtplx_frspec_draft_head", None) is not None and not explicit_force:
        return None, {"installed": False, "reason": "frspec_compact_active"}

    eff_temp = float(draft_sampler.temperature) if draft_sampler.temperature > 0 else 1.0
    eff_top_k = int(draft_sampler.top_k) if draft_sampler.top_k > 0 else 20
    eff_top_p = float(draft_sampler.top_p) if 0.0 < draft_sampler.top_p <= 1.0 else 0.95

    existing = getattr(text, "_mtplx_coarse_to_fine_draft_head", None)
    if existing is not None:
        if getattr(text, "_mtplx_draft_lm_head", None) is not existing:
            text._mtplx_draft_lm_head = existing
        # Refresh per-request sampling geometry so a greedy turn followed by a
        # sampled turn (or different temp/top_k/top_p) never runs stale mass gates.
        existing.temperature = eff_temp
        existing.top_k = eff_top_k
        existing.top_p = eff_top_p
        return existing, {
            "installed": True,
            "reused": True,
            "vocab_size": int(existing.vocab_size),
            "hidden_size": int(existing.hidden_size),
            "coarse_bits": int(existing.coarse_bits),
            "coarse_group_size": int(existing.coarse_group_size),
            "shortlist_k": int(existing.shortlist_k),
            "coarse_vocab_bytes": int(existing.coarse_vocab_bytes()),
        }

    source_head = (
        getattr(text, "_mtplx_frspec_saved_head", None)
        or getattr(text, "_mtplx_draft_lm_head", None)
        or getattr(text, "lm_head", None)
    )
    if source_head is None:
        return None, {"installed": False, "reason": "no_draft_lm_head"}
    if type(source_head) not in (nn.QuantizedLinear, nn.Linear):
        return None, {
            "installed": False,
            "reason": f"unsupported_head_type:{type(source_head).__name__}",
        }

    weight = getattr(source_head, "weight", None)
    if weight is None or getattr(weight, "ndim", 0) != 2:
        return None, {"installed": False, "reason": "no_2d_head_weight"}

    vocab_size = int(weight.shape[0])
    if isinstance(source_head, nn.QuantizedLinear):
        hidden_size = int(weight.shape[1]) * (32 // int(source_head.bits))
        src_group = int(getattr(source_head, "group_size", 64) or 64)
    else:
        hidden_size = int(weight.shape[1])
        src_group = 64

    # Avoid overhead on tiny synthetic test models unless explicitly forced.
    min_vocab = 64 if explicit_force else 4096
    if vocab_size < min_vocab or hidden_size < 64 or hidden_size % 64 != 0:
        return None, {
            "installed": False,
            "reason": f"below_threshold:V={vocab_size},H={hidden_size}",
        }

    from .draft_lm_head import CoarseToFineDraftLMHead, coarse_vocab_bytes
    from .memory_plan import coarse_draft_vocab_bytes_from_config
    from .system_memory import admission_shortfall_bytes, read_system_memory

    coarse_bits = int(os.environ.get("MTPLX_COARSE_TO_FINE_BITS", "3") or 3)
    if coarse_bits not in (2, 3):
        coarse_bits = 3
    coarse_group_size = 64 if src_group not in (32, 64) else src_group

    cfg_dict = getattr(rt, "raw_config", None)
    if not isinstance(cfg_dict, dict):
        cfg_obj = getattr(rt, "config", None)
        cfg_dict = cfg_obj if isinstance(cfg_obj, dict) else None
    budget_bytes = coarse_draft_vocab_bytes_from_config(
        cfg_dict, bits=coarse_bits, group_size=coarse_group_size, enabled=True
    )
    if budget_bytes <= 0:
        budget_bytes = coarse_vocab_bytes(
            vocab_size, hidden_size, bits=coarse_bits, group_size=coarse_group_size
        )

    shortfall = admission_shortfall_bytes(
        read_system_memory(), growth_bytes=int(budget_bytes), floor="shed"
    )
    if shortfall > 0:
        return None, {
            "installed": False,
            "reason": "memory_budget_refused",
            "required_bytes": int(budget_bytes),
            "shortfall_bytes": int(shortfall),
        }

    shortlist_k = min(512, max(16, vocab_size // 4))
    try:
        started = time.perf_counter()
        c2f = CoarseToFineDraftLMHead.from_head(
            source_head,
            coarse_bits=coarse_bits,
            coarse_group_size=coarse_group_size,
            shortlist_k=shortlist_k,
            mass_threshold=0.995,
            temperature=eff_temp,
            top_k=eff_top_k,
            top_p=eff_top_p,
        )
        text._mtplx_coarse_to_fine_draft_head = c2f
        text._mtplx_draft_lm_head = c2f
        return c2f, {
            "installed": True,
            "reused": False,
            "vocab_size": int(c2f.vocab_size),
            "hidden_size": int(c2f.hidden_size),
            "coarse_bits": int(c2f.coarse_bits),
            "coarse_group_size": int(c2f.coarse_group_size),
            "shortlist_k": int(c2f.shortlist_k),
            "coarse_vocab_bytes": int(c2f.coarse_vocab_bytes()),
            "priced_budget_bytes": int(budget_bytes),
            "build_s": round(time.perf_counter() - started, 3),
        }
    except Exception as exc:
        return None, {
            "installed": False,
            "reason": f"install_error:{type(exc).__name__}:{exc}",
        }


@contextlib.contextmanager
def _unwrap_c2f_full_head_scope(rt: MTPLXRuntime):
    """Temporarily restore full_head while building an mx.compile trace."""
    text = getattr(rt.model, "language_model", rt.model)
    cur = getattr(text, "_mtplx_draft_lm_head", None)
    if cur is not None and hasattr(cur, "full_head") and callable(
        getattr(cur, "screen_and_evaluate", None)
    ):
        text._mtplx_draft_lm_head = cur.full_head
        try:
            yield cur
        finally:
            text._mtplx_draft_lm_head = cur
    else:
        yield None


class _V3PanelFencedBinding:
    """Cell-fenced MoE binding over ``expert_block._Binding`` (Wave 3A-1).

    Preserves Class-A 4-launch for ``B==1, M=1..4`` on 35B (``top_k=8``) where it
    leads by 3-7%, and routes ``M >= 8`` (batched / tree verify / 8-row copy verify)
    or ``B > 1`` or arbitrary ``top_k != 8`` (Qwen4 ``top_k=10``) through pure-Metal
    ``expert_block.v3_panel.forward_v3_panel``.
    """

    def __init__(self, inner: Any, stats: dict[str, Any]) -> None:
        self._inner = inner
        self._stats = stats

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(self, h: mx.array | None, x: mx.array, *, draft: bool = False) -> mx.array | None:
        if x.ndim != 3:
            return self._inner(h, x, draft=draft)
        phase = current_attention_phase()
        if phase == "prefill":
            return self._inner(h, x, draft=draft)

        g = self._inner.geometry
        b, rows = int(x.shape[0]), int(x.shape[1])
        top_k = int(g.top_k)

        # Row-stable greedy verify (Issue #700) mandates M=1-identical quantized
        # matmul reductions across every row of an M>1 verify batch. Neither the
        # Class-A 4-launch kernel nor v3_panel uses row-stable GEMV for M>1, so
        # defer to the row-stable-hooked stock block when rows > 1.
        if rows > 1 and row_stable_verify_required():
            self._stats["stock_fallback_calls"] += 1
            return None

        # Class-A 4-launch leads on B==1, M=1..4, top_k==8 (35B-A3B). If the
        # inner Class-A binding declines (e.g. -expert_block switch off), defer
        # cleanly to stock rather than falling through to v3_panel at M=1..4.
        if b == 1 and 1 <= rows <= 4 and top_k == 8:
            out = self._inner(h, x, draft=draft)
            if out is not None:
                self._stats["class_a_4launch_calls"] += 1
                self._stats["class_a_widths"].add(rows)
                return out
            self._stats["stock_fallback_calls"] += 1
            return None

        # Route M >= 8, B > 1, or top_k != 8 (e.g. top_k=10 / Qwen4) via v3 affine panel!
        use_panel = (rows >= 8) or (b > 1) or (top_k != 8)
        if not use_panel:
            # M in 5..7, B==1, top_k==8: try inner wide plan first, else v3 panel.
            out = self._inner(h, x, draft=draft)
            if out is not None:
                self._stats["class_a_4launch_calls"] += 1
                self._stats["class_a_widths"].add(rows)
                return out
            use_panel = True

        if use_panel:
            from .kernels.expert_block import v3_panel

            _panel_ok, _panel_why = v3_panel.supports_geometry(g)
            if _panel_ok:
                try:
                    # Pass h directly: forward_v3_panel uses has_res=0 when h is None
                    # (zero wasted residual allocation and zero residual global read).
                    out = v3_panel.forward_v3_panel(self._inner.block, g, h, x)
                    self._stats["v3_panel_calls"] += 1
                    self._stats["v3_panel_rows"] += b * rows
                    self._stats["v3_panel_widths"].add(b * rows)
                    return out
                except Exception as exc:
                    self._stats["v3_panel_errors"] += 1
                    self._stats["last_error"] = f"{type(exc).__name__}: {exc}"
            elif _panel_why:
                self._stats["last_decline_reason"] = str(_panel_why)

        self._stats["stock_fallback_calls"] += 1
        return None


class _V3PanelOnlyBinding:
    """Direct pure-Metal affine panel binding for unbound MoE layers (e.g. top_k=10 / Qwen4)."""

    def __init__(self, block: Any, geometry: Any, stats: dict[str, Any]) -> None:
        self.block = block
        self.geometry = geometry
        self._stats = stats

    def __call__(self, h: mx.array | None, x: mx.array, *, draft: bool = False) -> mx.array | None:
        del draft
        if x.ndim != 3:
            return None
        if current_attention_phase() == "prefill":
            return None
        from .kernels.expert_block import v3_panel

        b, rows = int(x.shape[0]), int(x.shape[1])
        if rows > 1 and row_stable_verify_required():
            self._stats["stock_fallback_calls"] += 1
            return None
        try:
            out = v3_panel.forward_v3_panel(self.block, self.geometry, h, x)
            self._stats["v3_panel_calls"] += 1
            self._stats["v3_panel_rows"] += b * rows
            self._stats["v3_panel_widths"].add(b * rows)
            return out
        except Exception as exc:
            self._stats["v3_panel_errors"] += 1
            self._stats["last_error"] = f"{type(exc).__name__}: {exc}"
            self._stats["stock_fallback_calls"] += 1
            return None


def _ensure_v3_moe_panel_fence(rt: MTPLXRuntime) -> tuple[dict[str, Any], dict[str, int]]:
    """Install idempotent cell-fenced pure-Metal affine panel MoE routing on ``rt.model``."""
    model = getattr(rt, "model", None)
    if model is None or not _v3_moe_panel_fence_enabled():
        disabled = {
            "enabled": False,
            "reason": "no_model" if model is None else "env_disabled",
            "fenced_layers": 0,
            "panel_only_layers": 0,
            "class_a_4launch_calls": 0,
            "v3_panel_calls": 0,
            "v3_panel_rows": 0,
            "stock_fallback_calls": 0,
            "v3_panel_errors": 0,
            "class_a_widths": set(),
            "v3_panel_widths": set(),
        }
        return disabled, {}
    stats = getattr(model, "_mtplx_v3_moe_panel_stats", None)

    if stats is None:
        stats = {
            "enabled": True,
            "fenced_layers": 0,
            "panel_only_layers": 0,
            "class_a_4launch_calls": 0,
            "v3_panel_calls": 0,
            "v3_panel_rows": 0,
            "stock_fallback_calls": 0,
            "v3_panel_errors": 0,
            "class_a_widths": set(),
            "v3_panel_widths": set(),
            "last_error": None,
        }
        try:
            from .kernels import expert_block
            from .kernels.expert_block import geometry as eb_geometry
            from .kernels.expert_block import v3_panel

            text = getattr(model, "language_model", model)
            inner_model = getattr(text, "model", text)
            layers = list(getattr(inner_model, "layers", []) or [])
            mtp = getattr(text, "mtp", None)
            if mtp is not None:
                layers.extend(list(getattr(mtp, "layers", []) or []))

            for layer in layers:
                mlp = getattr(layer, "mlp", None)
                if mlp is None:
                    continue
                existing = getattr(layer, expert_block._ATTR, None) or getattr(
                    mlp, expert_block._ATTR, None
                )
                if isinstance(existing, (_V3PanelFencedBinding, _V3PanelOnlyBinding)):
                    continue
                if existing is not None:
                    wrapped = _V3PanelFencedBinding(existing, stats)
                    setattr(layer, expert_block._ATTR, wrapped)
                    setattr(mlp, expert_block._ATTR, wrapped)
                    stats["fenced_layers"] += 1
                    continue
                # Check if unbound routed MoE (e.g. top_k=10 / Qwen4) can use v3_panel directly.
                if getattr(mlp, "switch_mlp", None) is not None and getattr(
                    mlp, "shared_expert", None
                ) is not None:
                    try:
                        g = eb_geometry.of_block(mlp)
                    except Exception:
                        g = None
                    _panel_ok, _ = (
                        v3_panel.supports_geometry(g) if g is not None else (False, None)
                    )
                    if (
                        g is not None
                        and (int(g.experts) >= 64 or (int(g.experts) >= 16 and int(g.top_k) > 8))
                        and int(g.top_k) >= 4
                        and _panel_ok
                    ):
                        served_cls = expert_block._served(type(mlp))
                        panel_binding = _V3PanelOnlyBinding(mlp, g, stats)
                        mlp.__class__ = served_cls
                        setattr(layer, expert_block._ATTR, panel_binding)
                        setattr(mlp, expert_block._ATTR, panel_binding)
                        stats["panel_only_layers"] += 1
        except Exception as exc:
            stats["install_error"] = f"{type(exc).__name__}: {exc}"
        try:
            setattr(model, "_mtplx_v3_moe_panel_stats", stats)
        except Exception:
            pass

    base = {
        "class_a_4launch_calls": int(stats["class_a_4launch_calls"]),
        "v3_panel_calls": int(stats["v3_panel_calls"]),
        "v3_panel_rows": int(stats["v3_panel_rows"]),
        "stock_fallback_calls": int(stats["stock_fallback_calls"]),
        "v3_panel_errors": int(stats["v3_panel_errors"]),
    }
    return stats, base


def _v3_moe_panel_receipt(stats: dict[str, Any], base: dict[str, int]) -> dict[str, Any]:
    if not stats.get("enabled", False):
        return {"enabled": False, "reason": stats.get("reason", "disabled")}
    return {
        "enabled": True,
        "fenced_layers": int(stats.get("fenced_layers", 0)),
        "panel_only_layers": int(stats.get("panel_only_layers", 0)),
        "class_a_4launch_calls": int(stats["class_a_4launch_calls"]) - int(base.get("class_a_4launch_calls", 0)),
        "v3_panel_calls": int(stats["v3_panel_calls"]) - int(base.get("v3_panel_calls", 0)),
        "v3_panel_rows": int(stats["v3_panel_rows"]) - int(base.get("v3_panel_rows", 0)),
        "stock_fallback_calls": int(stats["stock_fallback_calls"]) - int(base.get("stock_fallback_calls", 0)),
        "v3_panel_errors": int(stats["v3_panel_errors"]) - int(base.get("v3_panel_errors", 0)),
        "class_a_widths": sorted(int(w) for w in stats.get("class_a_widths", ())),
        "v3_panel_widths": sorted(int(w) for w in stats.get("v3_panel_widths", ())),
    }


def _v3_dense_wiring_enabled() -> bool:
    """Cell-fenced V3 dense MLP (4<=M<=8) wiring for Qwen3.5/3.6/3.8 Dense is ON by default (Law 2)."""
    return _env_enabled_default_on("MTPLX_V3_DENSE_WIRING")


def _ensure_v3_dense_wiring(rt: MTPLXRuntime, compute_mode: Any) -> dict[str, Any]:
    """Idempotently install cell-fenced V3 dense wiring on Qwen3.5/3.6/3.8 Dense trunks.

    Strictly skips non-dense / MoE models, Qwen4 (which wires ``v3_dense_mlp``
    and ``v3_affine_panel`` directly inside ``mtplx/models/qwen4_exp.py``),
    Inkling, and Gemma4. Never imports ``mtplx.smode`` in LOSSLESS mode.
    """
    if not _v3_dense_wiring_enabled():
        return {"installed": False, "reason": "env_disabled"}
    backend_id = getattr(rt, "backend_id", None)
    if backend_id in {"gemma4_assistant", "inkling2_loop"}:
        return {"installed": False, "reason": f"backend:{backend_id}"}

    model = getattr(rt, "model", None)
    if model is None:
        return {"installed": False, "reason": "no_model"}
    text = getattr(model, "language_model", model)
    inner_model = getattr(text, "model", text)
    layers = list(getattr(inner_model, "layers", []) or [])
    if not layers:
        return {"installed": False, "reason": "no_layers"}

    has_dense_mlp = False
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        if getattr(mlp, "switch_mlp", None) is not None:
            return {"installed": False, "reason": "moe_model"}
        if type(mlp).__module__ == "mtplx.models.qwen4_exp":
            return {"installed": False, "reason": "qwen4_native_wiring"}
        if (
            hasattr(mlp, "gate_proj")
            and hasattr(mlp, "up_proj")
            and hasattr(mlp, "down_proj")
        ):
            has_dense_mlp = True
    if not has_dense_mlp:
        return {"installed": False, "reason": "no_dense_mlp_layers"}

    try:
        from .models.qwen35_v3_wiring import install_v3_dense_wiring

        report = install_v3_dense_wiring(rt, compute_mode=compute_mode)
        return {
            "installed": True,
            "family": str(report.family),
            "compute_mode": str(report.compute_mode),
            "mlp_layers_wired": int(report.mlp_layers_wired),
            "gdn_layers_wired": int(report.gdn_layers_wired),
            "attn_layers_wired": int(report.attn_layers_wired),
            "mlp_cell_fence": list(report.mlp_cell_fence),
        }
    except Exception as exc:
        return {
            "installed": False,
            "reason": f"install_error:{type(exc).__name__}: {exc}",
        }


class _SModeTieredRotKVCacheAdapter:
    """Adapter exposing ``mtplx.smode.TieredRotKVCache`` under MLX-LM's KVCache interface."""

    def __init__(self, tiered_cache: Any) -> None:
        self.tiered = tiered_cache
        self.offset: int = 0
        self._last_k: mx.array | None = None
        self._last_v: mx.array | None = None

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        # keys/values arrive as [B=1, Hkv, T_new, D]; TieredRotKVCache takes [Hkv, T_new, D].
        self.tiered.append(keys[0], values[0])
        self.offset = int(self.tiered.total_tokens)
        self._last_k = keys
        self._last_v = values
        return keys, values

    def trim(self, n: int) -> int:
        n_trim = max(0, int(n))
        if n_trim == 0:
            return 0
        tail_len = self.tiered.tail_len
        trimmed = min(n_trim, tail_len)
        if trimmed > 0 and self.tiered.tail_k is not None and self.tiered.tail_v is not None:
            new_tail = tail_len - trimmed
            if new_tail > 0:
                self.tiered.tail_k = self.tiered.tail_k[:, :new_tail, :]
                self.tiered.tail_v = self.tiered.tail_v[:, :new_tail, :]
            else:
                self.tiered.tail_k = None
                self.tiered.tail_v = None
            self.offset = int(self.tiered.total_tokens)
        return trimmed

    def is_trimmable(self) -> bool:
        return True

    def make_mask(self, n: int, **kwargs: Any):
        del kwargs
        return "causal" if int(n) > 1 else None

    @property
    def state(self):
        return (self.tiered.tail_k, self.tiered.tail_v)


class _SModeRequestSession:
    """Opt-in S-Mode request controller (NEVER instantiated or imported in LOSSLESS).

    Coordinates all four opt-in S-Mode levers:
    1. Tiered Rotated KV (``rot_int8`` in smode_std, ``rot_k5v4`` in smode_extreme)
       with lossless short-turn bypass below ``profile.kv_crossover_tokens``.
    2. Prefill-only W4A8/W8A8 linear projections keyed strictly by ``request_prompt_len``
       (never concurrent batch M), restored cleanly before decode starts.
    3. ``D_v``-axis block-32 GDN recurrent state compression (8-bit std, 4-bit extreme).
    4. ``SMODE_EXTREME`` relaxed speculative acceptance + exact analytic KL receipt.
    """

    def __init__(self, rt: MTPLXRuntime, compute_mode: Any, *, prompt_len: int, max_tokens: int) -> None:
        # Lazy import — guaranteed NEVER executed when compute_mode == LOSSLESS!
        from . import smode as _smode

        self._smode = _smode
        self.rt = rt
        self.compute_mode = compute_mode
        self.prompt_len = int(prompt_len)
        self.max_tokens = int(max_tokens)

        text = getattr(rt.model, "language_model", rt.model)
        model_type = str(getattr(getattr(text, "args", None), "model_type", "qwen3_5_moe") or "qwen3_5_moe")
        kv_crossover_env = os.environ.get("MTPLX_SMODE_KV_CROSSOVER")
        w4a8_min_env = os.environ.get("MTPLX_SMODE_PREFILL_W4A8_MIN_PROMPT_LEN")
        kv_tail_env = os.environ.get("MTPLX_SMODE_KV_TAIL_TOKENS")
        kwargs: dict[str, Any] = {"model_type": model_type}
        if kv_crossover_env is not None and kv_crossover_env.strip():
            kwargs["kv_crossover_tokens"] = int(kv_crossover_env)
        if w4a8_min_env is not None and w4a8_min_env.strip():
            kwargs["prefill_w4a8_min_prompt_len"] = int(w4a8_min_env)
        if kv_tail_env is not None and kv_tail_env.strip():
            kwargs["kv_tail_tokens"] = int(kv_tail_env)

        self.profile = _smode.build_smode_profile(compute_mode, **kwargs)
        self._telemetry_start = _smode.smode_telemetry_snapshot()

        # Prefill-only W4A8 counters
        ok_prefill, reason_prefill = _smode.should_use_prefill_w4a8(
            self.profile,
            phase=_smode.ExecutionPhase.PREFILL,
            request_prompt_len=self.prompt_len,
            concurrent_batch_m=self.prompt_len,
        )
        self.prefill_w4a8_eligible: bool = bool(ok_prefill)
        self.prefill_w4a8_reason: str = str(reason_prefill)
        self.prefill_w4a8_calls: int = 0
        self.prefill_w4a8_errors: int = 0

        # Tiered Rotated KV state (P1-8 short-turn bypass below crossover)
        self.tiered_rot_kv_active: bool = (self.prompt_len + self.max_tokens) > int(
            self.profile.kv_crossover_tokens
        )
        self.tiered_kv_adapters: dict[int, _SModeTieredRotKVCacheAdapter] = {}
        if not self.tiered_rot_kv_active:
            from .smode.profile import record_smode_short_turn_bypass

            record_smode_short_turn_bypass()

        # GDN Dv compression stats
        self.gdn_layers_compressed: int = 0
        self.gdn_compressed_bytes: int = 0
        self.gdn_uncompressed_bytes: int = 0
        self.gdn_compression_stages: list[str] = []

    def build_relaxed_policy(self):
        """Return active RelaxedAcceptancePolicy ONLY in SMODE_EXTREME."""
        from .engine.contracts import ComputeMode
        from .engine.v3_verifier import RelaxedAcceptancePolicy

        if self.compute_mode != ComputeMode.SMODE_EXTREME or not self.profile.relaxed_spec_accept_enabled:
            return None
        return RelaxedAcceptancePolicy(
            enabled=True,
            mode="ratio",
            tau=float(self.profile.relaxed_spec_accept_tau),
            delta=1.0,
            max_round_kl=float(self.profile.relaxed_spec_kl_budget),
        )

    @contextlib.contextmanager
    def prefill_w4a8_scope(self):
        """Activate prefill-only W4A8/W8A8 on text-trunk QuantizedLinear layers (NEVER vision tower!)."""
        if not self.prefill_w4a8_eligible:
            yield
            return

        _smode = self._smode
        profile = self.profile
        request_prompt_len = self.prompt_len
        session = self
        patched: list[tuple[Any, Any]] = []

        text = getattr(self.rt.model, "language_model", self.rt.model)
        inner = getattr(text, "model", text)
        layers = list(getattr(inner, "layers", []) or [])

        # Law 1: strictly iterate text.model.layers ONLY; never touch vision_tower/visual!
        candidates: list[Any] = []
        for layer in layers:
            for container_name in ("self_attn", "linear_attn", "mlp"):
                container = getattr(layer, container_name, None)
                if container is None:
                    continue
                for proj_name in (
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "out_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                    "in_proj_qkv",
                    "in_proj_z",
                ):
                    mod = getattr(container, proj_name, None)
                    if (
                        isinstance(mod, nn.QuantizedLinear)
                        and getattr(mod, "mode", "affine") == "affine"
                        and int(getattr(mod, "bits", 0)) in (4, 8)
                        and int(getattr(mod, "group_size", 0)) in (32, 64)
                        and getattr(mod, "scales", None) is not None
                        and getattr(mod, "biases", None) is not None
                    ):
                        candidates.append(mod)

        def _make_w4a8_wrapper(mod: Any, orig_cls: type):
            bits = int(mod.bits)
            gs = int(mod.group_size)
            k_dim = int(mod.weight.shape[1]) * (32 // bits)
            if k_dim % gs != 0:
                return None

            def _call(self_mod, x: mx.array):
                # Enforce prefill-only at runtime too!
                if current_attention_phase() != "prefill" or x.ndim < 2:
                    return orig_cls.__call__(self_mod, x)
                orig_shape = tuple(int(d) for d in x.shape)
                rows = int(x.size // k_dim)
                if rows < 16 or int(orig_shape[-1]) != k_dim:
                    return orig_cls.__call__(self_mod, x)
                try:
                    y2d = _smode.prefill_w4a8_linear(
                        x.reshape(rows, k_dim),
                        self_mod.weight,
                        self_mod.scales,
                        self_mod.biases,
                        profile,
                        phase=_smode.ExecutionPhase.PREFILL,
                        request_prompt_len=request_prompt_len,
                        w_bits=bits,
                        group_size=gs,
                        xor_recentered=False,
                        allow_refusal_return_none=True,
                    )
                    if y2d is not None:
                        session.prefill_w4a8_calls += 1
                        y = y2d.reshape(*orig_shape[:-1], int(self_mod.weight.shape[0]))
                        if getattr(self_mod, "bias", None) is not None:
                            y = y + self_mod.bias
                        return y
                except Exception:
                    session.prefill_w4a8_errors += 1
                return orig_cls.__call__(self_mod, x)

            return type(f"{orig_cls.__name__}_SModePrefillW4A8", (orig_cls,), {"__call__": _call})

        try:
            for mod in candidates:
                orig_cls = type(mod)
                sub_cls = _make_w4a8_wrapper(mod, orig_cls)
                if sub_cls is not None:
                    mod.__class__ = sub_cls
                    patched.append((mod, orig_cls))
            yield
        finally:
            for mod, orig_cls in patched:
                mod.__class__ = orig_cls

    def verify_decode_w4a8_refused(self) -> tuple[bool, str]:
        """Confirm prefill-only W4A8 refuses DECODE even when concurrent batch M is large."""
        return self._smode.should_use_prefill_w4a8(
            self.profile,
            phase=self._smode.ExecutionPhase.DECODE,
            request_prompt_len=1,
            concurrent_batch_m=256,
        )

    def maybe_convert_cache_to_tiered_rot_kv(self, cache: list[Any]) -> bool:
        """Convert full-attention KVCache layers into TieredRotKVCache adapters past crossover."""
        if not self.tiered_rot_kv_active or not cache:
            return False
        text = getattr(self.rt.model, "language_model", self.rt.model)
        inner = getattr(text, "model", text)
        layers = list(getattr(inner, "layers", []) or [])
        if len(layers) != len(cache):
            return False

        converted = False
        for idx, (layer, entry) in enumerate(zip(layers, cache)):
            if getattr(layer, "is_linear", False):
                continue
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            hq = int(getattr(attn, "num_attention_heads", getattr(attn, "n_heads", 0)) or 0)
            hkv = int(getattr(attn, "num_key_value_heads", getattr(attn, "n_kv_heads", 0)) or 0)
            hd = int(getattr(attn, "head_dim", 0) or 0)
            if hq <= 0 or hkv <= 0 or hd <= 0 or (hd % 32) != 0:
                continue
            tiered = self._smode.TieredRotKVCache(
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim=hd,
                profile=self.profile,
            )
            adapter = _SModeTieredRotKVCacheAdapter(tiered)
            # Migrate already-prefilled KV entries if present.
            if (
                hasattr(entry, "keys")
                and hasattr(entry, "values")
                and entry.keys is not None
                and entry.values is not None
                and int(getattr(entry, "offset", 0)) > 0
            ):
                off = int(entry.offset)
                adapter.update_and_fetch(entry.keys[:, :, :off, :], entry.values[:, :, :off, :])
            cache[idx] = adapter
            self.tiered_kv_adapters[idx] = adapter
            converted = True
        return converted

    @contextlib.contextmanager
    def tiered_rot_kv_attention_scope(self):
        """Route full-attention layers through TieredRotKVCache.attend when adapters are active."""
        if not self.tiered_kv_adapters:
            yield
            return

        text = getattr(self.rt.model, "language_model", self.rt.model)
        inner = getattr(text, "model", text)
        layers = list(getattr(inner, "layers", []) or [])
        patched: list[tuple[Any, type]] = []

        def _make_attn_wrapper(orig_cls: type):
            def _call(self_attn, x: mx.array, mask: Any = None, cache: Any = None):
                if not isinstance(cache, _SModeTieredRotKVCacheAdapter):
                    return orig_cls.__call__(self_attn, x, mask=mask, cache=cache)
                b, seq_len, _d = x.shape
                if b != 1:
                    return orig_cls.__call__(self_attn, x, mask=mask, cache=cache)

                q_proj_out = self_attn.q_proj(x)
                has_gate = hasattr(self_attn, "q_norm") and int(q_proj_out.shape[-1]) == 2 * int(
                    self_attn.num_attention_heads * self_attn.head_dim
                )
                if has_gate:
                    queries, gate = mx.split(
                        q_proj_out.reshape(b, seq_len, self_attn.num_attention_heads, -1),
                        2,
                        axis=-1,
                    )
                    gate = gate.reshape(b, seq_len, -1)
                else:
                    queries = q_proj_out.reshape(b, seq_len, self_attn.num_attention_heads, -1)
                    gate = None

                keys, values = self_attn.k_proj(x), self_attn.v_proj(x)
                if hasattr(self_attn, "q_norm") and self_attn.q_norm is not None:
                    queries = self_attn.q_norm(queries)
                queries = queries.transpose(0, 2, 1, 3)
                k_reshaped = keys.reshape(b, seq_len, self_attn.num_key_value_heads, -1)
                if hasattr(self_attn, "k_norm") and self_attn.k_norm is not None:
                    k_reshaped = self_attn.k_norm(k_reshaped)
                keys = k_reshaped.transpose(0, 2, 1, 3)
                values = values.reshape(b, seq_len, self_attn.num_key_value_heads, -1).transpose(
                    0, 2, 1, 3
                )
                rope_offset = int(cache.offset)
                # Preserve Law 1 post-image M-RoPE delta when self_attn.rope is a plain
                # nn.RoPE (DenseMRopeAdapter already resolves dense_mrope_state() from
                # the host cache offset, so we never double-count).
                from .dense_mrope import DenseMRopeAdapter, dense_mrope_state

                if not isinstance(self_attn.rope, DenseMRopeAdapter):
                    _dm_state = dense_mrope_state()
                    if _dm_state is not None and rope_offset >= int(_dm_state.length):
                        rope_offset += int(_dm_state.delta)
                    else:
                        from .attention_context import vision_rope_state

                        _vr_state = vision_rope_state()
                        if _vr_state is not None:
                            _vr_table, _vr_delta = _vr_state
                            if rope_offset >= int(_vr_table.shape[-1]):
                                rope_offset += int(_vr_delta)
                queries = self_attn.rope(queries, offset=rope_offset)
                keys = self_attn.rope(keys, offset=rope_offset)
                cache.update_and_fetch(keys, values)

                # Attend via S-Mode TieredRotKVCache (rot_int8 / rot_k5v4 Metal kernel!).
                out_3d = cache.tiered.attend(
                    queries[0],
                    softmax_scale=float(self_attn.scale),
                    causal=(seq_len > 1),
                )
                output = out_3d[None, ...].transpose(0, 2, 1, 3).reshape(b, seq_len, -1)
                if gate is not None:
                    output = output * mx.sigmoid(gate)
                return self_attn.o_proj(output)

            return type(f"{orig_cls.__name__}_SModeTieredRotKV", (orig_cls,), {"__call__": _call})

        try:
            for idx in self.tiered_kv_adapters:
                if idx < len(layers):
                    attn = getattr(layers[idx], "self_attn", None)
                    if attn is not None:
                        orig_cls = type(attn)
                        attn.__class__ = _make_attn_wrapper(orig_cls)
                        patched.append((attn, orig_cls))
            yield
        finally:
            for attn, orig_cls in patched:
                attn.__class__ = orig_cls

    def compress_gdn_states_dv(self, cache: list[Any], *, stage: str) -> int:
        """Apply Dv-axis block-32 GDN recurrent state compression (8-bit std, 4-bit extreme)."""
        if not cache or self.profile.gdn_state_bits not in (4, 8):
            return 0
        count = 0
        comp_bytes = 0
        orig_bytes = 0
        for entry in cache:
            try:
                state = entry[1]
            except Exception:
                continue
            if not isinstance(state, mx.array) or state.ndim != 4:
                continue
            dv = int(state.shape[2])
            if dv <= 0 or (dv % 32) != 0:
                continue
            compressed = self._smode.quantize_gdn_state_dv(state, self.profile)
            restored = self._smode.dequantize_gdn_state_dv(compressed, self.profile)
            mx.eval(restored)
            entry[1] = restored
            count += 1
            comp_bytes += int(compressed.compressed_bytes)
            orig_bytes += int(compressed.uncompressed_bytes)
        if count > 0:
            self.gdn_layers_compressed += count
            self.gdn_compressed_bytes = comp_bytes
            self.gdn_uncompressed_bytes = orig_bytes
            self.gdn_compression_stages.append(stage)
        return count

    def receipt(self, verifier_stats: dict[str, Any] | None = None) -> dict[str, Any]:
        snap = self._smode.smode_telemetry_snapshot()
        kv_stats_list = [ad.tiered.stats() for ad in self.tiered_kv_adapters.values()]
        if kv_stats_list:
            kv_total_bytes = sum(s.kv_bytes for s in kv_stats_list)
            kv_bf16_bytes = sum(s.bf16_equivalent_bytes for s in kv_stats_list)
            kv_summary: dict[str, Any] = {
                "active": True,
                "layers": len(kv_stats_list),
                "kv_mode": self.profile.kv_mode,
                "quant_len": int(kv_stats_list[0].quant_len),
                "tail_len": int(kv_stats_list[0].tail_len),
                "kv_bytes": int(kv_total_bytes),
                "bf16_equivalent_bytes": int(kv_bf16_bytes),
                "compression_ratio": round(
                    float(kv_bf16_bytes) / float(max(1, kv_total_bytes)), 3
                ),
                "short_turn_lossless_active": all(s.short_turn_lossless_active for s in kv_stats_list),
            }
        else:
            kv_summary = {
                "active": False,
                "kv_mode": self.profile.kv_mode,
                "short_turn_lossless_active": True,
            }

        gdn_ratio = (
            round(float(self.gdn_uncompressed_bytes) / float(max(1, self.gdn_compressed_bytes)), 3)
            if self.gdn_compressed_bytes > 0
            else 1.0
        )
        kl_tel = {}
        if verifier_stats:
            kl_tel = {
                "relaxed_enabled": bool(verifier_stats.get("relaxed_enabled", False)),
                "relaxed_accepts": int(verifier_stats.get("relaxed_accepts", 0)),
                "total_kl_nats": float(verifier_stats.get("total_kl_nats", 0.0)),
                "max_round_kl_nats": float(verifier_stats.get("max_round_kl_nats", 0.0)),
                "max_round_tv": float(verifier_stats.get("max_round_tv", 0.0)),
                "kl_fallback_rounds": int(verifier_stats.get("kl_fallback_rounds", 0)),
            }

        return {
            "compute_mode": _compute_mode_label(self.compute_mode),
            "active": True,
            "profile_digest": self.profile.profile_digest,
            "vision_precision": str(self.profile.vision_precision),
            "vision_tower_untouched": (
                "untouched" in str(self.profile.vision_precision).lower()
                or str(self.profile.vision_precision).lower() in ("bf16", "fp16", "lossless")
            ),
            "kv_crossover_tokens": int(self.profile.kv_crossover_tokens),
            "kv_tiered_rot": kv_summary,
            "prefill_w4a8": {
                "eligible": bool(self.prefill_w4a8_eligible),
                "reason": self.prefill_w4a8_reason,
                "calls": int(self.prefill_w4a8_calls),
                "errors": int(self.prefill_w4a8_errors),
            },
            "gdn_state_dv": {
                "bits": int(self.profile.gdn_state_bits),
                "layers_compressed": int(self.gdn_layers_compressed),
                "compressed_bytes": int(self.gdn_compressed_bytes),
                "uncompressed_bytes": int(self.gdn_uncompressed_bytes),
                "compression_ratio": gdn_ratio,
                "stages": list(self.gdn_compression_stages),
            },
            "relaxed_acceptance": bool(self.profile.relaxed_spec_accept_enabled),
            "kl_telemetry": kl_tel,
            "smode_pipelines_built": int(snap["smode_pipelines_built"]),
            "smode_bytes_allocated": int(snap["smode_bytes_allocated"]),
            "smode_dispatches": int(snap["smode_dispatches"]) - int(self._telemetry_start["smode_dispatches"]),
            "smode_short_turn_bypasses": int(snap["smode_short_turn_bypass"])
            - int(self._telemetry_start["smode_short_turn_bypass"]),
            "smode_refused_decode_w4a8": int(snap["smode_refused_decode_w4a8"])
            - int(self._telemetry_start["smode_refused_decode_w4a8"]),
        }


def _lossless_smode_receipt() -> dict[str, Any]:
    """Static zero-overhead receipt for LOSSLESS mode (NEVER imports mtplx.smode!)."""
    return {
        "compute_mode": "lossless",
        "active": False,
        "vision_tower_untouched": True,
        "relaxed_acceptance": False,
        "smode_pipelines_built": 0,
        "smode_bytes_allocated": 0,
    }


@dataclass
class GenerationStats:
    mode: Mode
    generated_tokens: int
    elapsed_s: float
    tok_s: float
    decode_elapsed_s: float = 0.0
    decode_tok_s: float = 0.0
    end_to_end_tok_s: float = 0.0
    benchmark_mode: str | None = None
    load_mtp: bool | None = None
    runtime_mtp_enabled: bool = False
    draft_head_installed: bool | None = None
    ar_return_hidden: bool = False
    forward_ar_hidden_calls: int = 0
    forward_ar_plain_calls: int = 0
    mtp_forward_calls: int = 0
    make_mtp_cache_calls: int = 0
    update_mtp_cache_calls: int = 0
    mtp_history_append_calls: int = 0
    full_logits_tokens_emitted: int = 0
    final_logits_tokens_emitted: int = 0
    logits_tokens_emitted: int = 0
    prefill_chunk_size: int = 0
    prefill_chunks: int = 0
    prefill_chunk_cache_cleanup_enabled: bool = False
    prefill_chunk_cache_cleanup_every: int = 1
    prefill_chunk_cache_cleanup_events: int = 0
    prefill_stock_cache_only_enabled: bool = False
    prefill_stock_cache_only_calls: int = 0
    prefill_omlx_external_enabled: bool = False
    prefill_omlx_external_calls: int = 0
    prefill_external_emit_logits_enabled: bool = True
    prefill_external_cache_only_calls: int = 0
    paged_kv_capacity_tokens: int = 0
    paged_kv_num_blocks: int = 0
    paged_active_array_calls: int = 0
    paged_active_array_time_s: float = 0.0
    paged_turboquant: bool = False
    paged_turboquant_k_quant: str = ""
    paged_turboquant_v_quant: str = ""
    paged_turboquant_attention_calls: int = 0
    paged_kv_quant: bool = False
    paged_kv_quant_mode: str = ""
    paged_kv_quant_attention_calls: int = 0
    paged_kv_quant_dequant_calls: int = 0
    paged_kv_quant_dequant_time_s: float = 0.0
    paged_kv_quant_dequant_tokens: int = 0
    paged_kv_quant_dequant_memo_hits: int = 0
    paged_kv_quant_dequant_memo_rebuilds: int = 0
    paged_kv_quant_kernel_calls: int = 0
    paged_gqa_sdpa_calls: int = 0
    paged_gqa_sdpa_calls_by_route: dict[str, int] = field(default_factory=dict)
    paged_gqa_sdpa_calls_by_phase: dict[str, int] = field(default_factory=dict)
    paged_gqa_sdpa_route_misses_by_phase_reason: dict[str, int] = field(
        default_factory=dict
    )
    paged_gqa_sdpa_route_misses_by_q_len: dict[str, int] = field(default_factory=dict)
    paged_gqa_sdpa_last_route_miss: dict[str, object] = field(default_factory=dict)
    attention_dense_fallback_calls: int = 0
    prefill_dense_fallback_calls: int = 0
    decode_dense_fallback_calls: int = 0
    ar_dense_fallback_calls: int = 0
    postcommit_dense_fallback_calls: int = 0
    paged_attention_bailouts_by_phase_reason: dict[str, int] = field(
        default_factory=dict
    )
    paged_attention_large_q_path: str = ""
    prefill_route: str = ""
    large_q_split_sdpa_fallback_calls: int = 0
    large_q_split_sdpa_fallback_calls_by_phase: dict[str, int] = field(
        default_factory=dict
    )
    prefill_large_q_split_sdpa_fallback_calls: int = 0
    decode_large_q_split_sdpa_fallback_calls: int = 0
    partitioned_paged_calls: int = 0
    partitioned_paged_calls_by_phase: dict[str, int] = field(default_factory=dict)
    prefill_partitioned_paged_calls: int = 0
    decode_partitioned_paged_calls: int = 0
    sessionbank_snapshot_bytes: int = 0
    sessionbank_skipped_oversized_snapshot: bool = False
    session_prompt_prefix_bank_commit: dict[str, object] = field(default_factory=dict)
    # Store-on-prefill telemetry ({} when the store did not run) and the
    # restore-return -> first-decode-iteration span. The span includes the
    # prompt-prefix bank commit plus graph/policy construction — it is setup
    # wall time that decode_elapsed_s already contains, NOT pure decode.
    session_prefill_store: dict[str, object] = field(default_factory=dict)
    pre_first_token_setup_s: float = 0.0
    # Passive probe (2026-08-06): served-entry truth, prompt-state wall
    # decomposition, first-primary-sample latency, and round-1 snapshots of
    # the existing cumulative timers. Observational only — no metric above
    # is redefined and no evaluation point moves.
    session_restore_served: dict[str, object] = field(default_factory=dict)
    # Recurrent checkpoints the prompt left for later turns, and an image
    # prompt's pre-image coverage (PromptState.checkpoint_coverage).
    session_checkpoints: dict[str, object] = field(default_factory=dict)
    # The forwards that read the prompt's new tokens: rows, wall and n-gram
    # wait of each (PromptState.prefill_forwards).
    prefill_forwards: dict[str, object] = field(default_factory=dict)
    prompt_state_total_time_s: float = 0.0
    prompt_state_unattributed_time_s: float = 0.0
    first_primary_sample_time_s: float = 0.0
    first_round: dict[str, object] = field(default_factory=dict)
    accepted_drafts: int = 0
    rejected_drafts: int = 0
    drafted_tokens: int = 0
    verify_time_s: float = 0.0
    verify_forward_time_s: float = 0.0
    verify_eval_time_s: float = 0.0
    verify_logits_eval_time_s: float = 0.0
    verify_hidden_eval_time_s: float = 0.0
    verify_joint_eval_time_s: float = 0.0
    verify_target_distribution_time_s: float = 0.0
    target_distribution_materialized_rows: int = 0
    target_distribution_materialized_windows: int = 0
    target_distribution_share: float = 0.0
    lazy_bonus_verify_calls: int = 0
    lazy_bonus_commit_time_s: float = 0.0
    verify_eval_unattributed_time_s: float = 0.0
    verify_hidden_mode: str = "default"
    draft_time_s: float = 0.0
    target_forward_time_s: float = 0.0
    prompt_eval_time_s: float = 0.0
    prompt_tps: float = 0.0
    prompt_target_prefill_time_s: float = 0.0
    prompt_mtp_history_time_s: float = 0.0
    prompt_target_prefill_tok_s: float = 0.0
    prompt_mtp_history_tok_s: float = 0.0
    cache_restore_time_s: float = 0.0
    mtp_history_policy: str = "cycle"
    mtp_history_window_tokens: int = 0
    mtp_history_position_base: int = 0
    mtp_history_live_resets: int = 0
    mtp_history_live_reset_threshold: int = 0
    cached_tokens: int = 0
    new_prefill_tokens: int = 0
    session_cache_hit: bool = False
    cache_source: str = "none"
    ssd_cache_hit: bool = False
    ssd_cached_tokens: int = 0
    ssd_restore_s: float = 0.0
    ssd_suffix_tokens: int = 0
    cache_miss_reason: str | None = None
    session_restore_mode: str = "cold"
    snapshot_time_s: float = 0.0
    accept_time_s: float = 0.0
    rollback_time_s: float = 0.0
    repair_time_s: float = 0.0
    commit_time_s: float = 0.0
    capture_commit_time_s: float = 0.0
    mtp_history_materialize_every: int = 0
    mtp_history_materialize_events: int = 0
    # Host time spent scheduling the draft history's unevaluated work (see
    # settle_mtp_history in generate_mtpk). append: before each history
    # commit inside the decode rounds, counted in draft_time_s. final: before
    # the final pending-token append and once when the generation ends, both
    # after elapsed_s is taken, so outside the generator's tok/s; the
    # server's request wall time includes it. Neither counts the GPU work the
    # scheduling hands off.
    mtp_history_append_settle_time_s: float = 0.0
    mtp_history_final_settle_time_s: float = 0.0
    clear_cache_every: int = 0
    clear_cache_events: int = 0
    clear_cache_time_s: float = 0.0
    trunk_cache_materialize_every: int = 0
    trunk_cache_materialize_events: int = 0
    trunk_cache_materialize_time_s: float = 0.0
    dirty_detach_components: list[str] = field(default_factory=list)
    dirty_detach_mode: str = "selected_slice_contiguous_eval"
    dirty_detach_gdn_every: int = 0
    dirty_detach_conv_every: int = 0
    dirty_detach_attn_every: int = 0
    dirty_detach_events: int = 0
    dirty_detach_time_s: float = 0.0
    dirty_detach_arrays: int = 0
    dirty_detach_bytes: int = 0
    live_output_detach_enabled: bool = False
    live_output_detach_mode: str = "contiguous_eval"
    live_output_detach_events: int = 0
    live_output_detach_time_s: float = 0.0
    live_output_detach_arrays: int = 0
    live_output_detach_bytes: int = 0
    state_rebase_every: int = 0
    state_rebase_events: int = 0
    state_rebase_time_s: float = 0.0
    state_root_eval_enabled: bool = False
    state_root_eval_include_mtp: bool = True
    state_root_eval_events: int = 0
    state_root_eval_time_s: float = 0.0
    state_root_eval_arrays: int = 0
    capture_commit_detach_components: list[str] = field(default_factory=list)
    capture_commit_detach_mode: str = "selected_slice_contiguous_eval"
    capture_commit_detach_gdn_every: int = 0
    capture_commit_detach_conv_every: int = 0
    capture_commit_detach_events: int = 0
    capture_commit_detach_time_s: float = 0.0
    capture_commit_detach_arrays: int = 0
    capture_commit_detach_bytes: int = 0
    trace_accounting_time_s: float = 0.0
    decode_trace_path: str | None = None
    decode_trace_run_id: str | None = None
    bonus_time_s: float = 0.0
    online_hidden_corrector_time_s: float = 0.0
    peak_memory_bytes: int = 0
    speculative_depth: int = 0
    requested_speculative_depth: int = 0
    long_context_mtp_depth_policy: dict[str, object] = field(default_factory=dict)
    fixed_m4_admission: dict[str, object] = field(default_factory=dict)
    # The dense families' sibling of fixed_m4_admission: whether the compiled
    # verify bank carried this request's positions, and why not otherwise.
    compiled_verify_admission: dict[str, object] = field(default_factory=dict)
    # Demotions recorded while this request ran (mtplx/demotions.py):
    # kind -> count. Exact on the serial scheduler.
    demotions: dict[str, int] = field(default_factory=dict)
    accepted_by_depth: list[int] = field(default_factory=list)
    drafted_by_depth: list[int] = field(default_factory=list)
    accept_probability_sum_by_depth: list[float] = field(default_factory=list)
    mean_accept_probability_by_depth: list[float | None] = field(default_factory=list)
    # Which commit path produced the stop token when finish_reason == "stop"
    # (#414 telemetry): accepted_draft | residual_correction | bonus |
    # primary | context_copy | repetition_stop | grammar_terminal | unknown.
    # None for length/aborted finishes and loops that don't stamp it.
    finish_stop_origin: str | None = None
    # Acceptance-EMA adaptive draft temperature (MTPLX_ADAPTIVE_DTEMP).
    # {} when the gate is off (quiet envelopes stay byte-stable — the server
    # stamps this into mtplx_stats and the request-log envelope only when
    # non-empty); an active/inactive summary dict otherwise. See
    # mtplx/adaptive_dtemp.py for the schedule and its 08-25 receipts.
    draft_sampler_adaptive_dtemp: dict[str, object] = field(default_factory=dict)
    skipped_drafts: int = 0
    bonus_tokens: int = 0
    correction_tokens: int = 0
    verify_calls: int = 0
    # Context-copy (prompt-lookup) drafting. Counters are cumulative per
    # generation; the per-round detail stays in events. accepted_tokens counts
    # verified matches (_cc_nacc), which can exceed emitted tokens when a stop
    # token truncates the accepted block. suspended/backoff_tokens are gauges
    # of the end-of-generation state, suspensions counts entries into backoff.
    context_copy_active: bool = False
    context_copy_probes: int = 0
    context_copy_rounds: int = 0
    context_copy_drafted_tokens: int = 0
    context_copy_accepted_blocks: int = 0
    context_copy_accepted_tokens: int = 0
    context_copy_suspensions: int = 0
    context_copy_capacity_growths: int = 0
    context_copy_suspended: bool = False
    context_copy_backoff_tokens: int = 0
    context_copy_disabled_reason: str | None = None
    # Why the installed A3B compiled target-prefix route did not take this
    # request (_a3b_route_decline_reason); None when it took it or none is
    # installed.
    a3b_route_declined: str | None = None
    # Prompt positions this turn's copy index took from the previous turn's
    # (0: built over the whole prompt: a first turn, another conversation).
    context_copy_index_reused_tokens: int = field(default=0, kw_only=True)
    context_copy_declines: dict[str, int] = field(default_factory=dict, kw_only=True)
    context_copy_limits: dict[str, int] = field(default_factory=dict, kw_only=True)
    context_copy_verify_rows: dict[str, int] = field(default_factory=dict, kw_only=True)
    context_copy_timing_s: dict[str, float] = field(default_factory=dict, kw_only=True)
    # MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN: rounds drafted with one eval, rounds whose
    # device prediction the host did not confirm (finished serially), and why
    # the lane stood aside when it did ("installed" when it ran).
    sampled_draft_chain_rounds: int = 0
    sampled_draft_chain_cuts: int = 0
    sampled_draft_chain_status: str = "off"
    # The compact-table guard (mtplx/compact_vocab_guard.py): the head the
    # request ended on, its switches and its window; empty when no table ran.
    compact_vocabulary_guard: dict[str, object] = field(default_factory=dict)
    launch_cuts: dict[str, dict] = field(default_factory=dict)
    # MTPLX_QWEN4_DRAFT_DEPTH_GATE (off by default): the threshold, the rounds
    # it stopped early and its table by how sure the first draft's
    # distribution was.
    sampled_draft_chain_gate: dict[str, object] = field(default_factory=dict)
    # Grammar-constrained decoding (response_format). constraint_completed is
    # None when no constraint was active, False when generation ended before
    # the grammar reached a complete document (truncation is never passed off
    # as valid output).
    constraint_active: bool = False
    constraint_completed: bool | None = None
    constraint_masked_steps: int = 0
    constraint_mask_time_s: float = 0.0
    graphbank: dict[str, object] = field(default_factory=dict)
    reject_path_counts: dict[str, int] = field(default_factory=dict)
    repair_time_by_reject_depth_s: dict[str, float] = field(default_factory=dict)
    deferred_correction_repairs: int = 0
    online_correction_cache: dict[str, object] = field(default_factory=dict)
    adapter_ensemble_q: dict[str, object] = field(default_factory=dict)
    mtp_topk_reranker: dict[str, object] = field(default_factory=dict)
    draft_core: dict[str, object] = field(default_factory=dict)
    #: MTPLX_QWEN4_DRAFT_K20_PRESCATTER receipt: ``{installed, rows, ...}``.
    draft_k20_prescatter: dict[str, object] = field(default_factory=dict)
    owned_recurrent_state: dict[str, object] = field(default_factory=dict)
    owned_attn_kv: dict[str, object] = field(default_factory=dict)
    repetition_stop_triggered: bool = False
    repetition_stop_reason: str | None = None
    # The answer ended between rounds because the fast path's bank could not
    # grow (graphbank.FixedM4GrowthRefused): what was asked and refused.
    memory_stop: dict[str, Any] | None = None
    repetition_stop_block_tokens: int = 0
    repetition_stop_repeats: int = 0
    repetition_stop_trimmed_tokens: int = 0
    repetition_stop_raw_tokens: int = 0
    loop_guard: dict[str, object] = field(default_factory=dict)
    thinking_guard: dict[str, object] = field(default_factory=dict)
    # Fork-EV shadow telemetry aggregate (MTPLX_FORKEV_TELEMETRY); empty dict
    # when the instrument is off. Schema: mtplx/forkev_telemetry.py snapshot().
    forkev: dict[str, object] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    inkling_attention: dict | None = field(default=None, kw_only=True)
    inkling_projections: dict | None = field(default=None, kw_only=True)
    inkling_convolution: dict | None = field(default=None, kw_only=True)
    inkling_draft_sampling: dict | None = field(default=None, kw_only=True)
    inkling_output_ids_sha256: str | None = field(default=None, kw_only=True)
    inkling_target_draw: str | None = field(default=None, kw_only=True)
    inkling_experts: dict | None = field(default=None, kw_only=True)
    inkling_fast: dict | None = field(default=None, kw_only=True)
    # MTPLX v3 per-session coverage, fast-win & opt-in S-Mode receipt fields (Wave 3A-1).
    compute_mode: str = field(default="lossless", kw_only=True)
    total_rounds: int = field(default=0, kw_only=True)
    native_rounds: int = field(default=0, kw_only=True)
    native_round_pct: float = field(default=0.0, kw_only=True)
    top_decline_reason: str | None = field(default=None, kw_only=True)
    round_decline_counters: dict[str, int] = field(default_factory=dict, kw_only=True)
    v3_lookup_chain: dict[str, object] = field(default_factory=dict, kw_only=True)
    v3_coarse_to_fine: dict[str, object] = field(default_factory=dict, kw_only=True)
    v3_moe_panel: dict[str, object] = field(default_factory=dict, kw_only=True)
    v3_verifier: dict[str, object] = field(default_factory=dict, kw_only=True)
    v3_smode: dict[str, object] = field(default_factory=dict, kw_only=True)
    v3_runtime_receipt: dict[str, object] = field(default_factory=dict, kw_only=True)

    def to_dict(self) -> dict:
        result = asdict(self)
        for key in ("context_copy_declines", "context_copy_limits", "context_copy_verify_rows", "context_copy_timing_s"):
            if not result[key]:
                result.pop(key)
        if not self.launch_cuts:
            result.pop("launch_cuts")
        if self.inkling_attention is None:
            result.pop("inkling_attention")
        if self.inkling_projections is None:
            result.pop("inkling_projections")
        if self.inkling_convolution is None:
            result.pop("inkling_convolution")
        if self.inkling_draft_sampling is None:
            result.pop("inkling_draft_sampling")
        if self.inkling_output_ids_sha256 is None:
            result.pop("inkling_output_ids_sha256")
        if self.inkling_target_draw is None:
            result.pop("inkling_target_draw")
        if self.inkling_experts is None:
            result.pop("inkling_experts")
        if self.inkling_fast is None:
            result.pop("inkling_fast")
        return result


@dataclass(frozen=True)
class FirstTokenLogprobs:
    """Raw next-token distribution behind the first generated token.

    ``logprob`` is the sampled token's log-probability and ``top`` the K most
    likely ``(token_id, logprob)`` pairs, sorted descending. Both come from a
    plain log-softmax of the target logits row that produced the token:
    before temperature, top-k/top-p, penalties, steering overlays or grammar
    masks, so they describe the model, not the sampler.
    """

    token_id: int
    logprob: float
    top: tuple[tuple[int, float], ...]


@dataclass
class GenerationOutput:
    tokens: list[int]
    text: str
    stats: GenerationStats
    final_state: GenerationFinalState | None = None
    finish_reason: str | None = None
    first_token_logprobs: FirstTokenLogprobs | None = None

    def to_dict(self) -> dict:
        return {
            "tokens": self.tokens,
            "text": self.text,
            "stats": self.stats.to_dict(),
            "finish_reason": self.finish_reason,
        }


@dataclass(frozen=True)
class RepetitionStopConfig:
    enabled: bool = False
    min_tokens: int = 768
    min_repeated_tokens: int = 192
    min_repeats: int = 4
    min_block_tokens: int = 1
    max_block_tokens: int = 96
    # Long-cycle stop (_LongCycleStop): exact loops whose period is above
    # max_block_tokens and at most max_cycle_tokens fire at
    # min_cycle_copies whole copies spanning min_cycle_span_tokens or more.
    max_cycle_tokens: int = 8192
    min_cycle_copies: int = 3
    min_cycle_span_tokens: int = 512


@dataclass(frozen=True)
class RepetitionStopResult:
    trim_start: int
    block_tokens: int
    repeats: int
    # Length of the suffix the stop removes (trim_start == len - this).
    # The long-cycle stop removes nothing and reports 0 here; its period and
    # copies are block_tokens and repeats.
    repeated_tokens: int
    # "exact_repeated_token_suffix" (short-block stop) or "long_cycle".
    reason: str = "exact_repeated_token_suffix"


def _repetition_stop_config(enabled: bool) -> RepetitionStopConfig:
    if not enabled:
        return RepetitionStopConfig(enabled=False)
    min_tokens = max(1, _env_int("MTPLX_REPETITION_STOP_MIN_TOKENS", 768))
    min_repeated_tokens = max(
        1,
        _env_int("MTPLX_REPETITION_STOP_MIN_REPEATED_TOKENS", 192),
    )
    min_repeats = max(2, _env_int("MTPLX_REPETITION_STOP_MIN_REPEATS", 4))
    min_block_tokens = max(1, _env_int("MTPLX_REPETITION_STOP_MIN_BLOCK_TOKENS", 1))
    max_block_tokens = max(
        min_block_tokens,
        _env_int("MTPLX_REPETITION_STOP_MAX_BLOCK_TOKENS", 96),
    )
    # A value at or below max_block_tokens leaves the long-cycle stop no
    # period to cover and turns it off on its own.
    max_cycle_tokens = _env_int("MTPLX_REPETITION_STOP_MAX_CYCLE_TOKENS", 8192)
    min_cycle_copies = max(2, _env_int("MTPLX_REPETITION_STOP_MIN_CYCLE_COPIES", 3))
    min_cycle_span_tokens = max(
        1,
        _env_int("MTPLX_REPETITION_STOP_MIN_CYCLE_SPAN_TOKENS", 512),
    )
    return RepetitionStopConfig(
        enabled=True,
        min_tokens=min_tokens,
        min_repeated_tokens=min_repeated_tokens,
        min_repeats=min_repeats,
        min_block_tokens=min_block_tokens,
        max_block_tokens=max_block_tokens,
        max_cycle_tokens=max_cycle_tokens,
        min_cycle_copies=min_cycle_copies,
        min_cycle_span_tokens=min_cycle_span_tokens,
    )


def _repetition_stream_holdback_tokens(config: RepetitionStopConfig) -> int:
    """Wire tail (in tokens) held back while the repetition stop is armed.

    F35 (2026-08-16): the serial loops emitted every token to the stream
    callback BEFORE the repetition trimmer ran, so the wire transcript kept
    the repeated garbage the non-stream lane trims — stream-vs-non-stream
    divergence and wire > usage. Holding this many trailing tokens off the
    wire keeps every steady-state trim inside the unsent tail: once the
    detector has run at least once, a first-fire trim is bounded by
    max(min_repeats * max_block, min_repeated_tokens + max_block) — a
    longer periodic run would already have fired one pass earlier (the
    shifted block is a rotation with the same period). The margin covers
    speculative lanes committing several tokens between detector passes
    (primary + accepted window + bonus + context-copy block, K<=24
    default). Returns 0 when the guard is disarmed: capped requests keep
    the exact historical emit pattern, byte for byte.
    """
    if not config.enabled:
        return 0
    window = max(
        int(config.min_repeats) * int(config.max_block_tokens),
        int(config.min_repeated_tokens) + int(config.max_block_tokens),
    )
    return window + 64


def _repetition_stream_emit_limit(
    total_tokens: int,
    config: RepetitionStopConfig,
    holdback: int,
) -> int:
    """Highest token index (exclusive) safe to hand the stream callback now.

    Tokens below ``min_tokens - holdback`` can stream immediately (the
    detector cannot run before ``min_tokens``, and a later steady-state
    fire never trims deeper than ``holdback``), so short armed responses
    stream exactly like today. One residual, documented divergence: the
    detector's very FIRST pass (at ``min_tokens``) may trim deeper than the
    holdback when the output was periodic from near the start; covering
    that would mean streaming nothing before ``min_tokens`` for every
    armed request, which is a worse product than the bounded residue.
    """
    if holdback <= 0:
        return total_tokens
    safe_prefix = max(0, int(config.min_tokens) - holdback)
    return max(total_tokens - holdback, min(total_tokens, safe_prefix))


def _repetition_stream_holdback_mode() -> str:
    """Wire-holdback policy for armed uncapped streams.

    "candidate" (default, 2.8.3): the F35 holdback engages only while the
    tail actually shows a forming loop. "strict": the 2.8.0-2.8.2 behavior
    (fixed holdback whenever armed). "off": the pre-F35 live wire (trim
    divergence possible on degenerate output).
    """
    raw = (
        (os.environ.get("MTPLX_REPETITION_STREAM_HOLDBACK") or "candidate")
        .strip()
        .lower()
    )
    return raw if raw in ("candidate", "strict", "off") else "candidate"


class _RepetitionStreamGate:
    """Candidate-gated F35 wire holdback (2.8.3 streaming-freeze fix).

    F35 (2.8.0) held a fixed detector-window tail (~448 tokens at defaults)
    off the wire for EVERY armed uncapped request. At chat rates that
    silenced the stream from token ~320 to ~min_tokens — a user-visible
    8-11 s freeze on every desktop chat, then a catch-up burst, plus a
    448-token vomit at end of response (the 2.8.2 field regression). The
    trim this protects against only fires on degenerate looping output, so
    the holdback now engages ONLY while the tail shows a forming loop: some
    block size in [min_block, max_block] with >= 2 consecutive tail copies
    spanning >= min_repeated_tokens // 2 (half the trimmer's span
    threshold, so the wire freezes well before the trimmer's fire point).
    Non-looping output streams with zero added latency, byte-for-byte the
    disarmed emit pattern. Residual divergence when a real trim fires is
    bounded by roughly (min_repeated_tokens // 2 + one commit batch) tokens
    of loop garbage that streamed before engagement — strictly less than
    the pre-F35 wire, which streamed the entire trimmed run.
    """

    __slots__ = ("config", "window", "mode", "engaged", "engagements", "engaged_at")

    def __init__(self, config: RepetitionStopConfig, window: int) -> None:
        self.config = config
        self.mode = _repetition_stream_holdback_mode()
        self.window = 0 if self.mode == "off" else max(0, int(window))
        self.engaged = self.mode == "strict" and self.window > 0
        # Observability (2026-08-18): every engagement is a deliberate
        # wire freeze — it must never be invisible again. Transition
        # logs let a stream-cadence report attribute any silence window
        # to this gate (or rule it out) without instrumented rebuilds.
        self.engagements = 0
        self.engaged_at = 0

    def _tail_candidate(self, tokens: list[int]) -> bool:
        cfg = self.config
        total = len(tokens)
        span_floor = max(2, int(cfg.min_repeated_tokens) // 2)
        if total < span_floor:
            return False
        max_block = min(int(cfg.max_block_tokens), total // 2)
        min_block = max(1, int(cfg.min_block_tokens))
        if max_block < min_block:
            return False
        for block in range(min_block, max_block + 1):
            tail = tokens[total - block :]
            repeats = 1
            cursor = total - block
            # Stop counting as soon as the span floor is provable — the
            # emit path only needs the boolean, not the full repeat count.
            while (
                cursor >= block
                and repeats * block < span_floor + block
                and tokens[cursor - block : cursor] == tail
            ):
                repeats += 1
                cursor -= block
            if repeats >= 2 and repeats * block >= span_floor:
                return True
        return False

    def emit_limit(self, tokens: list[int]) -> int:
        total = len(tokens)
        if self.window <= 0:
            return total
        if self.mode != "strict":
            was_engaged = self.engaged
            self.engaged = self._tail_candidate(tokens)
            if self.engaged and not was_engaged:
                self.engagements += 1
                self.engaged_at = total
                print(
                    f"[mtplx] repetition stream holdback engaged "
                    f"(n={self.engagements}, at_token={total})",
                    file=sys.stderr,
                )
            elif was_engaged and not self.engaged:
                print(
                    f"[mtplx] repetition stream holdback released "
                    f"(held {total - self.engaged_at} tokens)",
                    file=sys.stderr,
                )
        if not self.engaged:
            return total
        return _repetition_stream_emit_limit(total, self.config, self.window)


@dataclass
class PromptState:
    trunk_cache: list[Any]
    logits: Any
    hidden: Any | None
    committed_mtp_cache: Any | None
    token_prefix: tuple[int, ...]
    prompt_eval_time_s: float
    prompt_mtp_history_time_s: float = 0.0
    cache_restore_time_s: float = 0.0
    mtp_history_policy: str = "cycle"
    mtp_history_window_tokens: int = 0
    mtp_history_position_base: int = 0
    cached_tokens: int = 0
    suffix_tokens: int = 0
    cache_hit: bool = False
    cache_source: str = "none"
    ssd_cache_hit: bool = False
    ssd_cached_tokens: int = 0
    ssd_restore_s: float = 0.0
    cache_miss_reason: str | None = None
    restore_mode: str = "cold"
    # kvcache-v2: recurrent-only interior snapshots captured during cold
    # chunked prefill — (token_count, CacheSnapshot) ascending. Threaded into
    # SessionBank.put so sub-prefix restores can land on a recurrent-true
    # boundary instead of reusing recurrent state from the stored end.
    gdn_boundaries: list = field(default_factory=list)
    # One more of them, kept apart: the checkpoint taken where a one-copy
    # lease was restored at its end (LeaseReturn.anchor). Only the prompt's
    # own lease keeps it (one_copy.prompt_lease_fields); None on every other
    # restore.
    lease_point: tuple | None = None
    # Telemetry only: elapsed/split timings when the store-on-prefill
    # snapshot ran for this prompt state ({} when it did not run). This
    # store executes outside the prompt_eval_time_s window, so without a
    # timer its wall time is unattributable in per-request telemetry.
    prefill_store_snapshot: dict = field(default_factory=dict)
    # Passive probe: the entry actually SERVED by a bank restore for this
    # prompt state ({} on cold paths). Resolution diagnostics record
    # matches[0] before generation may skip it on achievable-boundary
    # checks, so served truth is recorded where the restore succeeds.
    restore_served: dict = field(default_factory=dict)
    # The recurrent checkpoints this prompt leaves for later turns
    # (checkpoint_anchors.checkpoint_coverage): positions, bytes, budget, and
    # for an image prompt how close to its first image the newest one sits
    # ({} when no session bank took part).
    checkpoint_coverage: dict = field(default_factory=dict)
    # The forwards that read this prompt's new tokens (_prefill_forwards).
    prefill_forwards: dict = field(default_factory=dict)


class PostcommitAbort(RuntimeError):
    """Raised when best-effort postcommit prefill yields to foreground work."""


def _check_postcommit_abort(abort_check: Callable[[], bool] | None) -> None:
    if abort_check is not None and bool(abort_check()):
        raise PostcommitAbort("foreground_preempted_postcommit")


@dataclass
class GenerationFinalState:
    final_trunk_cache: list[Any]
    final_logits: Any
    final_hidden: Any | None
    final_committed_mtp_cache: Any | None
    generated_token_ids: tuple[int, ...]
    safe_to_commit: bool
    finish_reason: str
    mtp_history_policy: str = "cycle"
    mtp_history_window_tokens: int = 0
    mtp_history_position_base: int = 0
    extra_state: dict[str, Any] | None = None
    # Optional pre-decode state for backends whose rolling cache cannot safely
    # reconstruct an earlier prompt boundary from the generated tail.
    prompt_boundary_cache: list[Any] | None = None
    prompt_boundary_logits: Any | None = None
    prompt_boundary_hidden: Any | None = None
    prompt_boundary_extra_state: dict[str, Any] | None = None
    # The prompt's recurrent checkpoints (``PromptState.gdn_boundaries``):
    # records at positions inside the prompt describe a prefix of the final
    # history too, so the generation-final commit can bank them. When the
    # admission skips the prompt-prefix commit, no other entry carries them.
    prompt_gdn_boundaries: tuple = ()


def _finish_reason_from_tokens(
    tokens: list[int],
    *,
    stop_token_ids: set[int],
    max_tokens: int,
) -> str:
    if any(_is_stop(token, stop_token_ids) for token in tokens):
        return "stop"
    return "length" if len(tokens) >= max_tokens else "stop"


def _detect_repeated_token_suffix(
    tokens: list[int],
    config: RepetitionStopConfig,
) -> RepetitionStopResult | None:
    if not config.enabled:
        return None
    token_count = len(tokens)
    if token_count < max(1, int(config.min_tokens)):
        return None
    max_block = min(
        max(1, int(config.max_block_tokens)),
        token_count // max(1, int(config.min_repeats)),
    )
    min_block = max(1, int(config.min_block_tokens))
    if max_block < min_block:
        return None
    # Necessary-condition pre-gate (#311 armed the stop on every request, so
    # this scan now sits on hot capped AR decode): any period-p suffix
    # repetition requires tokens[-1] == tokens[-1-p]. Plain integer compares,
    # no slicing — provably cannot change the fire point, only skip the
    # slice work when no period is even possible.
    last = tokens[token_count - 1]
    if not any(
        tokens[token_count - 1 - period] == last
        for period in range(min_block, max_block + 1)
    ):
        return None
    best: RepetitionStopResult | None = None
    for block_tokens in range(min_block, max_block + 1):
        block = tokens[token_count - block_tokens : token_count]
        repeats = 1
        cursor = token_count - block_tokens
        while (
            cursor >= block_tokens
            and tokens[cursor - block_tokens : cursor] == block
        ):
            repeats += 1
            cursor -= block_tokens
        repeated_tokens = repeats * block_tokens
        if repeats < int(config.min_repeats):
            continue
        if repeated_tokens < int(config.min_repeated_tokens):
            continue
        candidate = RepetitionStopResult(
            trim_start=token_count - repeated_tokens,
            block_tokens=block_tokens,
            repeats=repeats,
            repeated_tokens=repeated_tokens,
        )
        if best is None or candidate.repeated_tokens > best.repeated_tokens:
            best = candidate
    return best


# Long-cycle stop (2.12.0). The short-block scan above re-slices every block
# size on every commit, so its cost grows with the longest period it covers
# (per commit on a 16.9k-token output: 0.018 ms at 96 tokens, 0.28 ms at 512,
# 3.2 ms at 2,048), and loops longer than 96 tokens went unseen: on
# 2026-09-22 a 4-bit MiMo 9B build repeated a 1,323-token cycle 72 times
# (100,912 tokens, no answer) and a 129-token cycle 94 times. This detector
# does constant work per committed token (0.4 to 1.6 microseconds a commit,
# AR or three-token MTP rounds).
_LONG_CYCLE_WINDOW = 32
_LONG_CYCLE_HASH_BASE = 1_000_003
_LONG_CYCLE_HASH_MOD = (1 << 61) - 1


class _LongCycleStop:
    """Per-request exact-loop detector for periods above max_block_tokens.

    A rolling hash of the last _LONG_CYCLE_WINDOW committed tokens indexes
    where each window last ended. A window seen again P tokens later proposes
    period P, and each proposed period keeps an exact run counter
    (token[t] == token[t - P]) that the first mismatch drops. The stop fires
    when a run holds min_cycle_copies whole copies spanning at least
    min_cycle_span_tokens, and never before min_tokens (the stop's arming
    point). Hashes only propose; token comparisons decide, so a collision
    costs a few comparisons and can never fire.

    It trims nothing: its copies run to thousands of tokens that are already
    on the wire (the F35 holdback covers only the short-block window), so the
    response keeps them and the stream and non-stream results stay equal.

    State is bounded by max_cycle_tokens: a ring of the last
    max_cycle_tokens + 1 window hashes expires index entries as they fall out
    of range (about 1.2 MB at the 8,192 default).
    """

    __slots__ = (
        "_arm_at",
        "_drop",
        "_extra_copies",
        "_hash",
        "_last",
        "_min_period",
        "_min_span",
        "_ring",
        "_runs",
        "_seen",
        "_width",
    )

    def __init__(self, config: RepetitionStopConfig) -> None:
        self._min_period = int(config.max_block_tokens) + 1
        self._extra_copies = int(config.min_cycle_copies) - 1
        self._min_span = int(config.min_cycle_span_tokens)
        self._arm_at = max(1, int(config.min_tokens)) - 1
        self._width = int(config.max_cycle_tokens) + 1
        self._drop = pow(
            _LONG_CYCLE_HASH_BASE, _LONG_CYCLE_WINDOW, _LONG_CYCLE_HASH_MOD
        )
        self._reset()

    def _reset(self) -> None:
        self._seen = 0
        self._hash = 0
        # Window hash -> the position where that window last ended.
        self._last: dict[int, int] = {}
        # Slot q % width holds the hash of the window that ended at q.
        self._ring = [0] * self._width
        # Proposed period -> tokens its run still needs before it fires.
        self._runs: dict[int, int] = {}

    def _need(self, period: int) -> int:
        # A run of r tokens at period P ends in (r + P) // P whole copies
        # spanning r + P tokens.
        return max(self._extra_copies * period, self._min_span - period)

    def observe(self, tokens: list[int]) -> RepetitionStopResult | None:
        """Consume every token committed since the last call."""
        total = len(tokens)
        if total < self._seen:
            # The decode loops only grow the list until they stop; a rewind
            # invalidates the rolling state, so rebuild it from the start.
            self._reset()
        start = self._seen
        if total == start:
            return None
        window = _LONG_CYCLE_WINDOW
        base = _LONG_CYCLE_HASH_BASE
        mod = _LONG_CYCLE_HASH_MOD
        drop = self._drop
        h = self._hash
        last = self._last
        ring = self._ring
        width = self._width
        runs = self._runs
        min_period = self._min_period
        arm_at = self._arm_at
        fired = 0
        t = start
        for t in range(start, total):
            # int(): a numpy scalar in the list would overflow the hash math.
            token = int(tokens[t])
            if runs:
                for period in list(runs):
                    if tokens[t - period] != token:
                        del runs[period]
                        continue
                    left = runs[period] - 1
                    runs[period] = left
                    if left <= 0 and t >= arm_at and not fired:
                        fired = period
            if t >= window:
                h = (h * base + token - int(tokens[t - window]) * drop) % mod
            else:
                h = (h * base + token) % mod
            if t >= window - 1:
                slot = t % width
                stale = ring[slot]
                if last.get(stale) == t - width:
                    del last[stale]
                ring[slot] = h
                prev = last.get(h)
                last[h] = t
                if prev is not None and not fired:
                    period = t - prev
                    if period >= min_period and period not in runs:
                        need = self._need(period)
                        limit = min(need, prev + 1)
                        run = 0
                        while run < limit and tokens[t - run] == tokens[prev - run]:
                            run += 1
                        # Fewer than a window of matches is a hash collision.
                        if run >= window:
                            runs[period] = need - run
                            if need <= run and t >= arm_at:
                                fired = period
            if fired:
                break
        self._hash = h
        self._seen = t + 1
        if not fired:
            return None
        run = self._need(fired) - runs[fired]
        return RepetitionStopResult(
            trim_start=total,
            block_tokens=fired,
            repeats=(run + fired) // fired,
            repeated_tokens=0,
            reason="long_cycle",
        )


def _long_cycle_stop(config: RepetitionStopConfig) -> _LongCycleStop | None:
    """Per-request long-cycle detector; None when there is nothing to cover."""
    if not config.enabled or config.max_cycle_tokens <= config.max_block_tokens:
        return None
    return _LongCycleStop(config)


def _trim_repeated_suffix(
    tokens: list[int],
    config: RepetitionStopConfig,
    long_cycle: _LongCycleStop | None = None,
) -> RepetitionStopResult | None:
    result = _detect_repeated_token_suffix(tokens, config)
    if result is None:
        # The long-cycle stop keeps its own cursor, so callers that check
        # once per speculative round still hand it every committed token.
        return long_cycle.observe(tokens) if long_cycle is not None else None
    del tokens[result.trim_start :]
    return result


#: An allocation the memory refused during a restore's QSA resize, this request: (the restored cache's QSA layers,
#: the error). Set by ``_resize_restored_qsa_buffers``, read once by the verifier's resize, cleared when a request
#: starts its restore. Model work runs on one thread; the record is per thread all the same.
_RESTORE_RESIZE = threading.local()


def _clear_restore_resize_failure() -> None:
    _RESTORE_RESIZE.failure = None


def _note_restore_resize_failure(cache: Any, error: str) -> None:
    _RESTORE_RESIZE.failure = (tuple(id(entry) for entry in qsa_entries(cache)), str(error))


def _restore_resize_failure(cache: Any) -> str | None:
    held = getattr(_RESTORE_RESIZE, "failure", None)
    if held is None or held[0] != tuple(id(entry) for entry in qsa_entries(cache)):
        return None
    return held[1]


def _take_restore_resize_failure(cache: Any) -> str | None:
    error = _restore_resize_failure(cache)
    _RESTORE_RESIZE.failure = None
    return error


def _resize_restored_qsa_buffers(
    cache: Any,
    rt: Any = None,
    *,
    session_bank: Any | None = None,
    protect_ids: Sequence[int] | None = None,
) -> int:
    """Give a restored cache's QSA buffers the request's rows, one layer at a
    time, before its suffix is read. Returns the layers resized.

    A restore from a snapshot (the SSD tier's, or a copy of a durable entry)
    hands over buffers of exactly the restored rows, and the suffix's first
    forward grows every QSA layer to the request's rows target
    (``qwen4_exp.qsa_rows_target``) inside one evaluation: MLX allocates
    every new buffer before the GPU lets go of the old ones, so the
    conversation is held twice (window n4l2, 2026-11-12: a 247,546-token
    follow-up restored from SSD stopped past the engine's limit). Resizing
    one layer at a time holds one layer beside the conversation instead
    (``one_copy.resize_qsa_buffers``), and the buffers the forward and the
    verifier's bank then use are the same ones. A lease already holds the
    bank's rows and is left as it is, as is a cache outside a rows target
    (the dense lane, other models) or one with a layer that cannot be
    resized in place (the forward grows it as before).

    It asks and fails as the verifier's resize does (``_qwen4_fixed_m4_resize_held``):
    with ``rt``, each layer asks for its new bytes first
    (``_qwen4_fixed_m4_layer_fits``), and an allocation the memory refuses
    while a layer is written is kept, not raised. Either stop leaves every
    layer whole, at its old rows or the bank's, and the rest to the forward,
    which grows a short layer its own way, as before. After a refusal the
    verifier's resize asks again (idle bank entries giving way); after a
    refused allocation the turn verifies eagerly and the next request resizes
    the rest. 2.12.3 answered both on the eager verifier, and so does this.
    """

    from .models.qwen4_exp import qsa_rows_target_value

    rows = int(qsa_rows_target_value() or 0)
    if rows <= 0 or not qsa_entries(cache) or not qsa_buffers_short(cache, rows):
        return 0
    if _restore_resize_failure(cache) is not None:
        # This request's restore already met a refused allocation on these
        # layers: the verifier answers the turn eagerly; nothing is retried.
        return 0
    try:
        layers = layers_to_resize(cache, rows)
    except ValueError:
        return 0
    admit = None
    if rt is not None:
        admit = lambda need: _qwen4_fixed_m4_layer_fits(  # noqa: E731
            rt, need, session_bank=session_bank, protect_ids=protect_ids,
        )
    try:
        left = resize_qsa_buffers(cache, rows, admit=admit)
    except Exception as exc:
        # As the verifier's resize: an allocation the memory refuses while a
        # layer is written leaves that layer as it was. Anything else is not
        # the resize's to absorb.
        if not is_allocation_failure(exc):
            raise
        failure = f"{type(exc).__name__}: {exc}"
        mx.synchronize()
        _mlx_release_allocator_cache()
        left = layers_to_resize(cache, rows)
        _note_restore_resize_failure(cache, failure)
    return int(layers) - int(left)


def _prefill_restored_prompt_suffix(
    rt: MTPLXRuntime,
    restored: Any,
    suffix: list[int],
    *,
    base_hidden_variant: str,
    mtp_hidden_variant: str,
    mtp_history_policy: str,
    abort_check: Callable[[], bool] | None = None,
    chunk_callback: Callable[[dict[str, Any]], None] | None = None,
    tokens_total: int | None = None,
    cached_tokens: int = 0,
    chunk_started_s: float | None = None,
    gdn_boundary_sink: list[tuple[int, Any, Any]] | None = None,
    vision_splice: Any | None = None,
    stable_prefix_len: int | None = None,
    plan_ids: Sequence[int] | None = None,
) -> tuple[Any, Any, float, float]:
    """Extend a restored SessionBank prefix without one giant suffix forward.

    The old warm-prefix path sent the entire suffix through `forward_ar` with
    hidden capture and logits enabled. In OpenCode sessions that made a stale
    postcommit suffix behave like a full long-context prefill and, worse, it
    could not observe abort requests until the huge Metal graph completed. This
    uses a chunked cache-only prefill shape: cache-only or hidden-only chunks for
    the body, then a single final-token logits/hidden pass for decode startup.
    """

    if not suffix:
        raise ValueError("suffix must not be empty")
    _check_postcommit_abort(abort_check)
    _resize_restored_qsa_buffers(restored.cache, rt)
    target_forward_time = 0.0
    mtp_history_time = 0.0
    final_logits_only = _final_logits_prefill_enabled()
    tokens_total = int(tokens_total if tokens_total is not None else len(suffix))
    cached_tokens = max(0, int(cached_tokens))
    suffix_total = int(len(suffix))
    suffix_done = 0

    def _lookahead_plan(
        spans_rel: Sequence[tuple[int, int]],
    ) -> tuple[Sequence[int], list[tuple[int, int]]]:
        """(plan ids, spans) for this suffix's chunk grid, in PROMPT coords.

        A restored suffix is the same chunked prefill as a fresh prompt's,
        over a shorter span: the same two grid helpers, one ``stage()`` per
        chunk, in chunk order.  The one difference that matters to the PLE
        lookahead is where a chunk's n-gram history comes from -- the owner
        reads it off the RESTORED state cache, so the worker has to rebuild it
        from the whole prompt, not from the suffix alone.  Hence absolute
        spans over ``plan_ids``, which both callers already hold.

        The prompt is compared against the suffix rather than assumed: a plan
        whose tail is not what the chunks carry would make every
        ``span_index_of`` miss, and an armed lane reads a required span it
        never served as inertness.
        """

        from mtplx.ple_prefill_lookahead import enabled as _lookahead_enabled

        rel = [(int(start), int(end)) for start, end in spans_rel]
        if not _lookahead_enabled():
            # Unarmed: the scope is a no-op that only needs a non-empty plan
            # to know the prefill is not empty.  Walking the whole prompt here
            # would be host work on the control arm's TTFT path.
            return suffix, rel
        if (
            plan_ids is not None
            and len(plan_ids) == cached_tokens + len(suffix)
            and list(plan_ids[cached_tokens:]) == list(suffix)
        ):
            return plan_ids, [
                (cached_tokens + start, cached_tokens + end) for start, end in rel
            ]
        # No prompt handed down, or one that is not this suffix's: the suffix
        # alone is a correct plan for every chunk but the first, whose n-gram
        # history reaches back into the restored prefix.  That chunk's rows
        # then fail the row-equality check in `_take_prefill_lookahead` and it
        # pays the ordinary gather -- counted (`miss_row_mismatch`), exact,
        # never silent.
        return suffix, rel

    # A committed history needs a draft head to append to. Requiring
    # rt.mtp_enabled here is the chokepoint that keeps the hidden-only chunk
    # branch (and every append_history call) off target-only AR runtimes, whose
    # forward_ar returns logits alone — restore_or_prefill_prompt_state already
    # downgrades those to the cycle policy, and _append_mtp_history could not
    # run against them regardless.
    use_committed_mtp = (
        rt.mtp_enabled
        and _mtp_history_uses_committed_cache(mtp_history_policy)
        and restored.mtp_history_cache is not None
    )
    if use_committed_mtp:
        _dense_mrope = _dense_mrope_state_of(vision_splice)
        if _dense_mrope is not None and _mtp_cache_offset(
            restored.mtp_history_cache
        ) != int(restored.entry.prefix_len) - 1:
            # A full draft history holds one row per prefix token but the
            # last. A shorter one was reset in an earlier turn: its rows were
            # stored with the stock rope, so the rows appended now must match.
            _dense_mrope_release_draft_head(
                _dense_mrope, _DRAFT_HEAD_MISALIGNED_RESTORE_REASON
            )
    # Vision suffixes: the caller pre-advanced the cursor past pads inside
    # the restored prefix; trunk chunks consume the remaining rows
    # sequentially, history windows read the same rows cursor-free.
    splice_initial_cursor = (
        int(vision_splice.cursor) if vision_splice is not None else 0
    )

    def _suffix_chunk_embeddings(chunk_array: Any) -> Any | None:
        if vision_splice is None:
            return None
        from mtplx.vision.splice import spliced_chunk_embeddings

        return spliced_chunk_embeddings(rt.embed_tokens, chunk_array, vision_splice)

    def _history_window_embeddings(
        token_ids: list[int], window_start: int
    ) -> Any | None:
        if vision_splice is None or not token_ids:
            return None
        pad_id = vision_splice.image_pad_token_id
        if not any(token == pad_id for token in token_ids):
            return None
        from mtplx.vision.splice import spliced_embeddings_for_window

        rows_before = splice_initial_cursor + sum(
            1 for token in suffix[:window_start] if token == pad_id
        )
        return spliced_embeddings_for_window(
            rt.embed_tokens,
            mx.array([token_ids]),
            vision_splice,
            rows_before=rows_before,
        )

    def _check_splice_consumed() -> None:
        if vision_splice is not None and vision_splice.remaining() > 0:
            raise ValueError(
                "vision splice overflow: restored-suffix prefill left "
                f"{vision_splice.remaining()} unconsumed vision rows"
            )

    def emit_chunk(chunk_len: int, chunk_elapsed: float, started: float) -> None:
        if chunk_callback is None:
            return
        try:
            phase_start = chunk_started_s if chunk_started_s is not None else started
            elapsed = max(0.0, time.perf_counter() - phase_start)
            new_done = max(0, min(suffix_total, suffix_done))
            tokens_done = max(0, min(tokens_total, cached_tokens + new_done))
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
            chunk_callback(
                {
                    "phase": "chunk",
                    "tokens_done": tokens_done,
                    "tokens_total": tokens_total,
                    "cached_tokens": cached_tokens,
                    "new_prefill_tokens": suffix_total,
                    "elapsed_s": elapsed,
                    "prefill_tok_s": cumulative_tok_s,
                    "cumulative_prefill_tok_s": cumulative_tok_s,
                    "prefill_wall_tok_s": cumulative_tok_s,
                    "live_prefill_tok_s": (
                        chunk_tok_s if chunk_tok_s is not None else cumulative_tok_s
                    ),
                    "chunk_size": int(chunk_len),
                    "chunk_elapsed_s": chunk_elapsed,
                    "chunk_prefill_tok_s": chunk_tok_s,
                }
            )
        except Exception:
            pass

    def append_history(
        hidden_states: Any, token_ids: list[int], window_start: int = 0
    ) -> None:
        nonlocal mtp_history_time
        if not use_committed_mtp or not token_ids:
            return
        mtp_history_time += _append_mtp_history(
            rt,
            restored.mtp_history_cache,
            hidden_states,
            token_ids,
            phase="prefill",
            mtp_hidden_variant=mtp_hidden_variant,
            force_eval=True,
            input_embeddings=_history_window_embeddings(token_ids, window_start),
        )
        _check_postcommit_abort(abort_check)

    if use_committed_mtp and restored.hidden is not None:
        append_history(restored.hidden, [int(suffix[0])], window_start=0)

    # kvcache-v2 small-suffix fast path: warm restores usually leave a tail of
    # tens-to-hundreds of tokens, and the chunked body/final split plus its
    # per-chunk forced evals costs more than the math (measured 154-524 tok/s
    # on 33-199-token suffixes at 4k-48k). One fused forward with final-only
    # logits does the same work with two eval barriers total. Large suffixes
    # keep the chunked path for abort responsiveness.
    # A stable prompt-prefix edge inside the suffix must become a chunk
    # boundary so the gdn capture records recurrent state exactly there —
    # the fused single-forward cannot capture interior boundaries, so it
    # defers to the chunked path in that case (same tokens, one extra
    # launch; no re-evaluation).
    # The same holds for the end of the system prompt when this prefill
    # resumed below it (another session's state).
    _suffix_edges = _mandatory_prefill_edges(
        stable_prefix_len,
        gdn_boundary_sink,
        cached_tokens=int(cached_tokens),
        length=max(0, len(suffix) - 1),
    )
    fused_max = _small_suffix_fused_max()
    if 0 < len(suffix) <= fused_max and not _suffix_edges:
        fused_array = mx.array([suffix])
        fused_embeddings = _suffix_chunk_embeddings(fused_array)
        started = time.perf_counter()
        fused_gather_before = _ple_stage_seconds()
        # One fused forward is one `stage()`: nothing to look ahead TO, which
        # is the lane's own `single_span` decline -- counted in the W84
        # receipt by the scope, never a raise.
        with (
            _ple_prefill_lookahead_scope(
                rt, *_lookahead_plan([(0, len(suffix))])
            ),
            attention_phase("prefill"),
        ):
            suffix_logits, suffix_hidden = _forward_ar_optional_hidden(
                rt,
                fused_array,
                cache=restored.cache,
                hidden_variant=base_hidden_variant,
                emit_logits=True,
                logits_keep=1 if final_logits_only else None,
                input_embeddings=fused_embeddings,
            )
        if suffix_hidden is None:
            _eval(suffix_logits)
        else:
            _eval(suffix_logits, suffix_hidden)
        chunk_elapsed = time.perf_counter() - started
        target_forward_time += chunk_elapsed
        # The same per-forward record the chunked loops keep (the n-gram
        # gather is a host stall inside this wall), so a warm turn's prefill
        # can be split into "the GPU was slow" and "the host was late".
        _record_prefill_chunk(
            start=float(cached_tokens),
            end=float(cached_tokens + len(suffix)),
            wall_s=chunk_elapsed,
            ple_gather_s=_ple_stage_seconds() - fused_gather_before,
            group_chunks=1.0,
        )
        _runtime_count(rt, "restored_suffix_prefill_fused")
        _runtime_count(rt, "prefill_chunks")
        suffix_done = suffix_total
        emit_chunk(suffix_total, chunk_elapsed, started)
        _check_postcommit_abort(abort_check)
        if len(suffix) > 1 and suffix_hidden is not None:
            append_history(
                suffix_hidden[:, :-1, :],
                [int(token) for token in suffix[1:]],
                window_start=1,
            )
        target_forward_time += _maybe_repage_target_prefill_cache(
            rt, restored.cache
        )
        _check_splice_consumed()
        if _prefill_chunk_trace_enabled():
            _emit_prefill_chunk_trace(
                "restored_suffix_fused",
                suffix_tokens=float(len(suffix)),
                cached_tokens=float(cached_tokens),
                target_forward_s=target_forward_time,
                mtp_history_s=mtp_history_time,
            )
        return (
            suffix_logits[:, -1, :],
            suffix_hidden[:, -1:, :] if suffix_hidden is not None else None,
            target_forward_time,
            mtp_history_time,
        )

    capture_boundaries = (
        gdn_boundary_sink is not None
        and _cache_has_recurrent_entries(restored.cache)
    )
    # Whether the checkpoints may reshape this prefill (the tail ladder, the
    # stable edge, in-forward captures). An image prompt's sink may not: it
    # records only at the plain chunk ends.
    shape_boundaries = capture_boundaries and _sink_cuts_forwards(
        gdn_boundary_sink
    )
    body = suffix[:-1]
    body_array = None
    spans: list[tuple[int, int]] = []
    _inforward_hooks = (
        _resolve_inforward_boundary_hooks(rt, vision_splice=vision_splice)
        if shape_boundaries
        else None
    )
    _inforward_edges: tuple[int, ...] = ()
    if body:
        body_array = mx.array([body])
        spans, _inforward_edges = _prefill_boundary_plan(
            len(body),
            capture_boundaries=shape_boundaries,
            inforward=_inforward_hooks is not None,
            tail_interval=_gdn_boundary_tail_interval(),
            mandatory_edges=_suffix_edges,
        )
    # PLE n-gram prefill lookahead (MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD, off by
    # default), wired to the warm loop exactly as to the cold one: chunk k+1's
    # 32,768 sidecar rows are hashed and page-warmed on a worker thread while
    # chunk k's forward owns the GPU.  The final single-token pass below stays
    # OUTSIDE the scope, as it does on the cold path.  A one-token suffix has
    # no chunk loop at all -- the final pass IS its prefill -- so the scope is
    # opened on that single span and declines itself as `single_span`, which
    # is the lane's by-design decline, counted, never a raise.
    with _ple_prefill_lookahead_scope(
        rt, *_lookahead_plan(spans or [(0, len(suffix))])
    ):
        for start, end in spans:
            _check_postcommit_abort(abort_check)
            chunk_array = body_array[:, start:end]
            chunk_embeddings = _suffix_chunk_embeddings(chunk_array)
            started = time.perf_counter()
            chunk_gather_before = _ple_stage_seconds()
            with (
                attention_phase("prefill"),
                _inforward_capture_scope(
                    _inforward_hooks, _inforward_edges, start, end
                ) as _capture_rows,
            ):
                if use_committed_mtp:
                    logits_chunk, hidden_chunk = rt.forward_ar(
                        chunk_array,
                        cache=restored.cache,
                        return_hidden=True,
                        hidden_variant=base_hidden_variant,
                        emit_logits=False,
                        input_embeddings=chunk_embeddings,
                    )
                else:
                    hidden_chunk = None
                    logits_chunk = _prefill_cache_only_forward(
                        rt,
                        chunk_array,
                        restored.cache,
                        input_embeddings=chunk_embeddings,
                    )
            _captured = (
                _inforward_hooks[1](restored.cache) if _capture_rows else {}
            )
            _eval_prefill_chunk(logits_chunk, hidden_chunk, restored.cache, _captured)
            chunk_elapsed = time.perf_counter() - started
            target_forward_time += chunk_elapsed
            # The same two numbers the cold loop records, for the same reason:
            # the PLE gather is a host stall INSIDE the chunk's wall, so a
            # reader can separate "the GPU was slow" from "the host was late"
            # on a warm restore too.  Without it the driver's per-chunk
            # receipt was empty for every request the session bank served.
            _record_prefill_chunk(
                start=float(cached_tokens + start),
                end=float(cached_tokens + end),
                wall_s=chunk_elapsed,
                ple_gather_s=_ple_stage_seconds() - chunk_gather_before,
                group_chunks=1.0,
            )
            _runtime_count(rt, "restored_suffix_prefill_chunks")
            _runtime_count(rt, "prefill_chunks")
            suffix_done = min(suffix_total, end)
            emit_chunk(end - start, chunk_elapsed, started)
            _check_postcommit_abort(abort_check)

            # Boundaries recorded INSIDE this forward come first: their
            # positions are below the span end captured next.
            _bank_inforward_boundaries(
                rt,
                gdn_boundary_sink,
                restored.cache,
                _captured,
                _capture_rows,
                span_start=start,
                position_base=cached_tokens,
                hidden_chunk=hidden_chunk,
            )
            del _captured
            if capture_boundaries:
                # Warm prefills must capture boundaries exactly like cold
                # ones (absolute positions; hidden of the chunk's last token
                # when committed-MTP hidden is available) — otherwise every
                # entry banked after a warm restore is boundary-free and the
                # boundary-true block restore fails closed on it.
                _capture_gdn_boundary(
                    gdn_boundary_sink,
                    cached_tokens + end,
                    restored.cache,
                    hidden_last=(
                        hidden_chunk[:, -1:, :]
                        if hidden_chunk is not None
                        else None
                    ),
                )
            if hidden_chunk is not None:
                append_history(
                    hidden_chunk,
                    [int(token) for token in suffix[start + 1 : end + 1]],
                    window_start=start + 1,
                )
            del hidden_chunk
            del logits_chunk
            target_forward_time += _prefill_chunk_cache_cleanup(rt)
            _check_postcommit_abort(abort_check)
            if _yield_prefill_chunk_to_higher_priority():
                _check_postcommit_abort(abort_check)

    started = time.perf_counter()
    _check_postcommit_abort(abort_check)
    final_array = mx.array([[suffix[-1]]])
    final_embeddings = _suffix_chunk_embeddings(final_array)
    with attention_phase("prefill"):
        suffix_logits, suffix_hidden = _forward_ar_optional_hidden(
            rt,
            final_array,
            cache=restored.cache,
            hidden_variant=base_hidden_variant,
            emit_logits=True,
            logits_keep=1 if final_logits_only else None,
            input_embeddings=final_embeddings,
        )
    if suffix_hidden is None:
        _eval(suffix_logits)
    else:
        _eval(suffix_logits, suffix_hidden)
    chunk_elapsed = time.perf_counter() - started
    target_forward_time += chunk_elapsed
    final_token_s = chunk_elapsed
    target_forward_time += _maybe_repage_target_prefill_cache(rt, restored.cache)
    suffix_done = suffix_total
    emit_chunk(1, chunk_elapsed, started)
    _check_postcommit_abort(abort_check)
    _check_splice_consumed()
    if _prefill_chunk_trace_enabled():
        _emit_prefill_chunk_trace(
            "restored_suffix_chunked",
            suffix_tokens=float(len(suffix)),
            cached_tokens=float(cached_tokens),
            target_forward_s=target_forward_time,
            mtp_history_s=mtp_history_time,
            final_token_s=final_token_s,
        )
    return (
        suffix_logits[:, -1, :],
        suffix_hidden[:, -1:, :] if suffix_hidden is not None else None,
        target_forward_time,
        mtp_history_time,
    )


def _emit_prefill_restore_progress(
    callback: Callable[[dict[str, Any]], None] | None,
    *,
    tokens_total: int,
    cached_tokens: int,
    new_prefill_tokens: int,
    started_s: float,
    cache_source: str | None = None,
    ssd_cache_hit: bool = False,
    ssd_cached_tokens: int = 0,
    ssd_restore_s: float = 0.0,
    ssd_suffix_tokens: int | None = None,
    reread: dict[str, Any] | None = None,
) -> None:
    """Publish useful prefill state immediately after a prefix restore.

    ``reread`` (mtplx.prefill_plan.reread_facts): what matched, where the
    state resumes and how much is recomputed, published before the replay.
    """

    if callback is None:
        return
    cached_tokens = max(0, int(cached_tokens))
    tokens_total = max(0, int(tokens_total))
    new_prefill_tokens = max(0, int(new_prefill_tokens))
    try:
        payload: dict[str, Any] = {
            "phase": "chunk",
            "tokens_done": min(tokens_total, cached_tokens),
            "tokens_total": tokens_total,
            "cached_tokens": cached_tokens,
            "new_prefill_tokens": new_prefill_tokens,
            "elapsed_s": max(0.0, time.perf_counter() - float(started_s)),
            "cache_hit": cached_tokens > 0,
        }
        if cache_source:
            payload["cache_source"] = str(cache_source)
        if reread is not None:
            payload["reread"] = dict(reread)
        if ssd_cache_hit:
            payload.update(
                {
                    "ssd_cache_hit": True,
                    "ssd_cached_tokens": int(ssd_cached_tokens),
                    "ssd_restore_s": float(ssd_restore_s),
                    "ssd_suffix_tokens": (
                        int(ssd_suffix_tokens)
                        if ssd_suffix_tokens is not None
                        else new_prefill_tokens
                    ),
                }
            )
        callback(payload)
    except Exception:
        pass


def _cache_offset(cache: Any) -> int:
    if not cache:
        return 0
    try:
        return int(getattr(cache[0], "offset", 0) or 0)
    except Exception:
        return 0


def _trim_cache_to_offset(cache: Any, offset: int) -> bool:
    target = max(0, int(offset))
    if not cache:
        return target == 0
    trims: list[tuple[Callable[[int], Any], int]] = []
    for entry in cache:
        current = int(getattr(entry, "offset", target) or 0)
        if current < target:
            return False
        delta = current - target
        trim = getattr(entry, "trim", None)
        if not callable(trim):
            return False
        if delta <= 0:
            continue
        max_rollback = getattr(entry, "max_rollback", None)
        if max_rollback is not None and delta > int(max_rollback):
            return False
        trims.append((trim, delta))
    for trim, delta in trims:
        trimmed = int(trim(delta))
        if trimmed != delta:
            return False
    return True


def _entry_matches_restore_lookup(
    entry: Any,
    rt: MTPLXRuntime,
    *,
    hidden_variant: str | None,
    template_hash: str | None,
    mtp_history_policy: str | None,
    draft_head_identity: str | None,
    policy_fingerprint: str | None,
) -> bool:
    if getattr(entry, "model_path", None) != str(rt.model_path):
        return False
    if (
        hidden_variant is not None
        and getattr(entry, "hidden_variant", None) != hidden_variant
    ):
        return False
    if (
        template_hash is not None
        and getattr(entry, "template_hash", None) != template_hash
    ):
        return False
    entry_policy = getattr(entry, "mtp_history_policy", None)
    if mtp_history_policy is not None:
        if entry_policy != mtp_history_policy:
            committed = {"committed", "last_window"}
            if entry_policy not in committed or mtp_history_policy not in committed:
                return False
    if (
        draft_head_identity is not None
        and getattr(entry, "draft_head_identity", None) != draft_head_identity
    ):
        return False
    if (
        policy_fingerprint is not None
        and getattr(entry, "policy_fingerprint", None) != policy_fingerprint
    ):
        return False
    if getattr(entry, "mtp_snapshot_epoch", None) is not None and int(
        getattr(entry, "mtp_snapshot_epoch")
    ) != int(getattr(entry, "snapshot_epoch", 0)):
        return False
    return True


def _near_prefix_restore_enabled() -> bool:
    return not _env_falsey("MTPLX_SESSION_NEAR_PREFIX_RESTORE")


def _opencode_compact_tool_history_policy(policy_fingerprint: str | None) -> bool:
    fingerprint = str(policy_fingerprint or "")
    return (
        "tool_prompt_mode=compact" in fingerprint
        and "tool_contract=compact_tool_contract:schema_free:v1" in fingerprint
        and "opencode_prompt_contract=opencode_agent" in fingerprint
    )


def _note_near_prefix_miss(session_bank: Any, reason: str | None) -> None:
    """Keep the RAM-lane refusal next to the bank's prefix diagnostic.

    The SSD lookup that runs after a refused candidate reports its own
    ``ssd_prefix_miss``; without this note the RAM reason (for example
    ``boundary_not_better``) was only visible under
    MTPLX_DEBUG_PREFIX_DIVERGENCE.
    """
    if reason is None:
        return
    diagnostic = getattr(session_bank, "last_prefix_diagnostic", None)
    if isinstance(diagnostic, dict):
        diagnostic["ram_miss_reason"] = reason


def _restore_near_prefix_prompt_state(
    rt: MTPLXRuntime,
    prompt_ids: list[int],
    *,
    base_hidden_variant: str,
    mtp_hidden_variant: str,
    mtp_history_policy: str,
    session_bank: Any,
    template_hash: str | None,
    draft_head_identity: str | None,
    policy_fingerprint: str | None,
    min_restore_tokens: int = 0,
    floor_on_ssd: bool = False,
    allow_block_prefix: bool | None = None,
    abort_check: Callable[[], bool] | None = None,
    chunk_callback: Callable[[dict[str, Any]], None] | None = None,
    chunk_started_s: float | None = None,
    cache_factory: Callable[[], Any] | None = None,
    stable_prefix_len: int | None = None,
    match_ids: Sequence[int] | None = None,
    checkpoint_image_spans: Sequence[tuple[int, int]] = (),
    vision_splice: Any | None = None,
    session_id: str | None = None,
    reread: Callable[[int, str], dict[str, Any]] | None = None,
) -> PromptState | None:
    """min_restore_tokens: the floor a candidate must beat, what the exact
    lane would restore. floor_on_ssd: that floor is a spilled entry's length,
    not a resident one's; a candidate in RAM then only has to reach it (see
    the loop).

    match_ids: the prompt as the bank knows it, when that differs from the
    model ids: an image prompt's content-keyed view (vision_bank_key_ids).

    checkpoint_image_spans: an image prompt's image spans; the suffix prefill
    keeps no recurrent checkpoint inside one (see ``_checkpoint_sink``).

    session_id: the requesting conversation. Another conversation's lease is
    served as a copy of the shared prefix (session_bank._lease_owned_by).

    reread(restore_point, source) builds the facts the prefill event carries
    before the suffix replay (restore_or_prefill_prompt_state passes it).

    An image prompt is matched in its keyed view, never on raw ids: every pad
    id equals every other, so a raw match ran into images whose embeddings
    came from other pixels (the 2026-08-07 pillar alias-leg regression), and
    this lane used to be capped at the first image for that reason. A keyed
    match is content-true: the same text and the same pixels at the same
    positions. A restore still never cuts an image
    (``vision.splice.image_safe_restore_len``); the bank applies that to its
    own candidates, and this lane applies it to the SSD tier's as well.
    """
    if not _near_prefix_restore_enabled() or len(prompt_ids) < 2:
        return None
    image_keyed = match_ids is not None
    if image_keyed:
        from mtplx.vision.splice import image_safe_restore_len

        if len(match_ids) != len(prompt_ids):
            raise ValueError("the keyed view must cover the prompt token for token")
    candidates = getattr(session_bank, "near_prefix_candidates", None)
    if not callable(candidates):
        return None
    max_gap = max(0, _env_int("MTPLX_SESSION_NEAR_PREFIX_MAX_TOKEN_GAP", 8))
    min_match = max(1, _env_int("MTPLX_SESSION_NEAR_PREFIX_MIN_MATCH_TOKENS", 64))
    block_prefix_enabled = (
        block_prefix_restore_enabled()
        if allow_block_prefix is None
        else bool(allow_block_prefix)
    )
    block_size = max(1, _env_int("MTPLX_SESSION_PREFIX_BLOCK_SIZE", 256))
    block_min_match = max(
        block_size,
        _env_int("MTPLX_SESSION_BLOCK_PREFIX_MIN_MATCH_TOKENS", 512),
    )
    candidates_seen = 0
    first_reject: str | None = None
    _prefix_restore_fn = getattr(session_bank, "restore_entry_prefix_cache", None)
    _prefix_restore_supports_served = callable(
        _prefix_restore_fn
    ) and _accepts_served_out(_prefix_restore_fn)
    _prefix_restore_supports_session = callable(
        _prefix_restore_fn
    ) and _accepts_keyword(_prefix_restore_fn, "session_id")
    # Pass the serve floor so the bank's resident-duplicate shadow gate can
    # mirror THIS caller's eligibility exactly (explicit capability
    # attribute; duck-typed banks get the legacy call shape).
    _candidates_kwargs: dict[str, Any] = {}
    if getattr(session_bank, "SUPPORTS_NEAR_PREFIX_MIN_RESTORE", False):
        _candidates_kwargs["min_restore_tokens"] = int(min_restore_tokens)
    # Taken off the list as each one is tried, so a refused candidate is not
    # held while a later one's suffix prefill runs: the cold tier decodes its
    # best row into a candidate before this lane can refuse it (5.4 GB on
    # 2026-10-09, refused as a whole prefix, held through a 54K-token prefill
    # that the memory guard then stopped). The untried rest go before that
    # prefill too.
    pending = list(
        candidates(
            match_ids if image_keyed else as_token_tuple(prompt_ids),
            max_token_gap=max_gap,
            min_matched_tokens=min_match,
            **_candidates_kwargs,
            block_size=block_size,
            block_min_matched_tokens=block_min_match,
            allow_block_prefix=block_prefix_enabled,
            model_path=str(rt.model_path),
            mtp_enabled=bool(rt.mtp_enabled),
            hidden_variant=base_hidden_variant,
            template_hash=template_hash,
            mtp_history_policy=mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=policy_fingerprint,
        )
    )
    while pending:
        entry, matched = pending.pop(0)
        _check_postcommit_abort(abort_check)
        candidates_seen += 1
        matched = int(matched)
        if image_keyed:
            matched = image_safe_restore_len(
                match_ids,
                matched,
                reforwards_last_token=not bool(getattr(entry, "has_recurrent", False)),
            )
        cache_source = str(getattr(entry, "cache_source", "ram") or "ram")
        ssd_cache_hit = bool(getattr(entry, "ssd_cache_hit", False)) or cache_source == "ssd"
        # A candidate in RAM only has to reach a floor that stands for a
        # spilled entry: it restores as much, reads nothing back and makes no
        # second copy of the conversation. After a cancelled answer the next
        # turn read 118K tokens from SSD for a point the cancelled prompt's
        # own lease held (12 November).
        floor = int(min_restore_tokens)
        if floor_on_ssd and not ssd_cache_hit:
            floor -= 1

        def _near_debug(reason: str) -> None:
            if os.environ.get("MTPLX_DEBUG_PREFIX_DIVERGENCE"):
                print(
                    f"[mtplx] near-prefix reject: entry_len="
                    f"{int(getattr(entry, 'prefix_len', 0) or 0)} "
                    f"matched={matched} min_restore={floor} "
                    f"reason={reason}",
                    file=sys.stderr,
                    flush=True,
                )

        def _near_reject(reason: str) -> None:
            # Candidates arrive best-first: the first refusal explains the miss.
            nonlocal first_reject
            if first_reject is None:
                first_reject = reason
            _near_debug(reason)

        if matched <= floor:
            _near_reject("matched_below_min_restore")
            continue
        if matched < 2 or matched >= int(getattr(entry, "prefix_len", 0) or 0):
            _near_reject("matched_out_of_range")
            continue
        if not _entry_matches_restore_lookup(
            entry,
            rt,
            hidden_variant=base_hidden_variant,
            template_hash=template_hash,
            mtp_history_policy=mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=policy_fingerprint,
        ):
            _near_reject("identity_mismatch")
            continue
        committed_history_required = _mtp_history_uses_committed_cache(
            mtp_history_policy
        )
        has_committed_history = (
            entry.mtp_history_snapshot is not None
            or getattr(entry, "mtp_history_cache_ref", None) is not None
        )
        if committed_history_required and not has_committed_history:
            _near_reject("missing_committed_mtp_history")
            continue
        if getattr(entry, "has_recurrent", False):
            # Every partial restore of a recurrent entry lands at the newest
            # recurrent boundary at/below `matched`, not at `matched` itself
            # (the GDN state cannot be trimmed; tiny gaps included since
            # 2026-09-08). A candidate is only worth taking when that
            # achievable point still beats the exact-prefix alternative --
            # otherwise a boundary-quantized restore silently LOSES tokens vs
            # the plain exact restore (observed: block candidate matched=2560
            # restoring at 2354 while an exact 2383-entry existed).
            probe = getattr(entry, "recurrent_boundary_at_or_below", None)
            achievable = 0
            if callable(probe):
                boundary_probe = probe(matched)
                if boundary_probe is not None:
                    achievable = int(boundary_probe[0])
            if achievable <= floor:
                _near_reject(f"boundary_not_better:{achievable}")
                continue

        prefix_restore = None
        cache_restore_time_s = 0.0
        restore_entry_prefix_cache = getattr(
            session_bank, "restore_entry_prefix_cache", None
        )
        if callable(restore_entry_prefix_cache):
            # kvcache-v2: prefer the zero-copy reference lease whenever the
            # entry still owns live buffers; clone is the fallback for
            # consumed leases and snapshot-only entries. (Pre-v2 this was
            # clone-first, paying O(bytes) even when a free lease existed.)
            restore_modes = (
                ["reference"]
                if getattr(entry, "live_ref_only", False)
                else ["reference", "clone"]
                if getattr(entry, "cache_ref", None) is not None
                else ["clone"]
            )
            bank_served: dict[str, Any] = {}
            for restore_mode in restore_modes:
                # Fresh dict per attempt: a failed reference attempt must not
                # pollute the successful clone attempt's telemetry. Only the
                # winning attempt's dict is retained.
                attempt_served: dict[str, Any] = {}
                restore_kwargs: dict[str, Any] = {"served_out": attempt_served}
                if not _prefix_restore_supports_served:
                    restore_kwargs = {}
                if _prefix_restore_supports_session:
                    restore_kwargs["session_id"] = session_id
                restore_started = time.perf_counter()
                prefix_restore = restore_entry_prefix_cache(
                    rt,
                    entry,
                    matched,
                    mode=restore_mode,
                    cache_factory=cache_factory,
                    **restore_kwargs,
                )
                cache_restore_time_s += time.perf_counter() - restore_started
                if prefix_restore is not None:
                    bank_served = attempt_served
                    break
        else:
            restore_started = time.perf_counter()
            cache = cache_factory() if cache_factory is not None else rt.make_cache()
            restore_cache(
                cache,
                entry.cache_snapshot,
                restore_meta_state=cache_factory is None,
            )
            if _trim_cache_to_offset(cache, matched - 1):
                mtp_history_cache = None
                if entry.mtp_history_snapshot is not None:
                    mtp_history_cache = rt.make_mtp_cache()
                    restore_cache(mtp_history_cache, entry.mtp_history_snapshot)
                    if not _trim_cache_to_offset(mtp_history_cache, matched - 1):
                        mtp_history_cache = None
                        cache = None
                if cache is not None:
                    prefix_restore = (cache, mtp_history_cache, "clone")
            cache_restore_time_s = time.perf_counter() - restore_started
        if prefix_restore is None:
            _near_reject(
                "restore_failed:"
                + str(getattr(session_bank, "last_miss_reason", None))
            )
            continue
        _near_debug("served")
        boundary_hidden = None
        if len(prefix_restore) == 5:
            (
                cache,
                mtp_history_cache,
                storage_restore_mode,
                restore_point,
                boundary_hidden,
            ) = prefix_restore
        elif len(prefix_restore) == 4:
            cache, mtp_history_cache, storage_restore_mode, restore_point = (
                prefix_restore
            )
        else:  # legacy 3-tuple session banks (duck-typed callers)
            cache, mtp_history_cache, storage_restore_mode = prefix_restore
            restore_point = matched
        restore_point = int(restore_point)
        boundary_restore = boundary_hidden is not None or restore_point < matched
        use_bank_boundary = getattr(rt, "session_restore_uses_bank_boundary", False)
        if use_bank_boundary:
            # This runtime's window and draft checkpoints include the last token even
            # when the read kept no hidden tensor. Replaying that token duplicates a row.
            boundary_restore = bank_served.get("boundary_used", boundary_restore)
        served_truth: dict[str, Any] = {
            "entry_prefix_len": int(getattr(entry, "prefix_len", 0) or 0),
            "entry_token_hash": str(getattr(entry, "token_hash", "") or ""),
            "requested_matched": int(matched),
            "actual_restore_point": int(restore_point),
            "boundary_restore": bool(boundary_restore),
            "storage_restore_mode": str(storage_restore_mode),
            "lazy_kv": bool(getattr(entry, "lazy_kv", False)),
            "candidate_index": int(candidates_seen),
            "bank": bank_served,
        }
        _done_at = getattr(entry, "cold_encode_completed_at", None)
        served_truth["encode_completed"] = _done_at is not None
        if _done_at is not None:
            served_truth["encode_completed_age_s"] = round(
                max(0.0, time.monotonic() - float(_done_at)), 3
            )
        # A one-copy lease taken at a boundary goes back to the bank at that
        # boundary on every way out of this candidate but serving it (the
        # checks below, a yielding postcommit, a cancel, an error).
        lease_back = (
            one_copy_lease_return(
                session_bank,
                rt,
                restore_mode=storage_restore_mode,
                cache=cache,
                mtp_history_cache=mtp_history_cache,
                token_ids=(
                    tuple(entry.token_ids[:restore_point])
                    if getattr(entry, "token_ids", None) is not None
                    else None
                ),
                hidden=boundary_hidden,
                source=entry,
                boundaries=_inherited_gdn_boundaries(
                    entry,
                    restore_point,
                    budget_bytes=getattr(session_bank, "checkpoint_budget_bytes", None),
                ),
            )
            if boundary_hidden is not None or (
                use_bank_boundary and boundary_restore and storage_restore_mode == "reference_lease"
            )
            else None
        )
        served = False
        try:
            if committed_history_required and mtp_history_cache is None:
                continue
            if (
                boundary_restore
                and committed_history_required
                and boundary_hidden is None
            ):
                # Without the boundary's hidden state the committed MTP history
                # cannot resume exactly at b; running a seed forward instead would
                # advance the recurrent state twice. Fail closed to the next
                # candidate (or cold).
                if use_bank_boundary:
                    rt.note_session_restore_decline("missing_boundary_hidden")
                    _near_reject("missing_boundary_hidden")
                continue
            ssd_restore_s = float(getattr(entry, "ssd_restore_s", 0.0) or 0.0)
            ssd_cached_tokens = restore_point if ssd_cache_hit else 0
            total_cache_restore_time_s = (
                cache_restore_time_s + ssd_restore_s if ssd_cache_hit else cache_restore_time_s
            )

            _check_postcommit_abort(abort_check)
            # Before any forward writes into it (the seed forward below
            # included), so no forward grows every layer at once.
            _resize_restored_qsa_buffers(cache, rt)
            if boundary_restore:
                # Boundary-true restore: KV and recurrent state both sit exactly
                # at restore_point; token restore_point-1 must NOT be re-run (the
                # recurrent state already consumed it). The suffix prefill below
                # regenerates logits; MTP history resumes from boundary_hidden.
                logits = None
                hidden = boundary_hidden
                repair_time = 0.0
                if use_bank_boundary and chunk_started_s is None:
                    chunk_started_s = restore_started
            else:
                started = time.perf_counter()
                with attention_phase("prefill"):
                    logits, hidden = _forward_ar_optional_hidden(
                        rt,
                        mx.array([[int(prompt_ids[restore_point - 1])]]),
                        cache=cache,
                        hidden_variant=base_hidden_variant,
                        emit_logits=True,
                        logits_keep=1 if _final_logits_prefill_enabled() else None,
                    )
                if hidden is None:
                    _eval(logits)
                else:
                    _eval(logits, hidden)
                repair_time = time.perf_counter() - started
            _check_postcommit_abort(abort_check)
            restore_kind_base = (
                "block_prefix" if int(entry.prefix_len) - matched > max_gap else "near_prefix"
            )
            if restore_point < matched:
                restore_kind_base = f"{restore_kind_base}_boundary"
            restore_kind_suffix = (
                "reference_lease"
                if str(storage_restore_mode) == "reference_lease"
                else "clone"
            )
            restore_kind = f"{restore_kind_base}_{restore_kind_suffix}"
            if ssd_cache_hit:
                restore_kind = f"ssd_{restore_kind}"
            try:
                diagnostic = getattr(session_bank, "last_prefix_diagnostic", None)
                if isinstance(diagnostic, dict):
                    diagnostic["restore_kind"] = restore_kind
                    diagnostic["cache_source"] = cache_source
                    diagnostic["ssd_cache_hit"] = bool(ssd_cache_hit)
                    diagnostic["ssd_cached_tokens"] = int(ssd_cached_tokens)
                    diagnostic["ssd_restore_s"] = float(ssd_restore_s)
            except Exception:
                pass
            suffix = list(prompt_ids[restore_point:])
            if boundary_restore and not suffix:
                boundary_logits = getattr(entry, "boundary_logits", None)
                if (
                    boundary_logits is None
                    or not isinstance(boundary_logits, (tuple, list))
                    or len(boundary_logits) < 2
                    or boundary_logits[1] is None
                    or int(boundary_logits[0]) != restore_point
                ):
                    # A boundary restore has no seed logits; decode cannot start from
                    # an empty suffix. (Only reachable when a boundary coincides with
                    # a fully-contained prompt — fall through to other candidates.)
                    if use_bank_boundary:
                        rt.note_session_restore_decline("missing_boundary_logits")
                        _near_reject("missing_boundary_logits")
                    continue
                logits = boundary_logits[1][:, None]
            inherited_boundaries = _inherited_gdn_boundaries(
                entry,
                restore_point,
                budget_bytes=getattr(session_bank, "checkpoint_budget_bytes", None),
            )
            restored = SimpleNamespace(
                entry=SimpleNamespace(prefix_len=restore_point),
                cache=cache,
                logits=logits[:, -1, :] if logits is not None else None,
                hidden=hidden[:, -1:, :] if hidden is not None else None,
                mtp_history_cache=mtp_history_cache,
                restore_mode=restore_kind,
            )
            _emit_prefill_restore_progress(
                chunk_callback,
                tokens_total=len(prompt_ids),
                cached_tokens=restore_point,
                new_prefill_tokens=len(suffix),
                started_s=chunk_started_s if chunk_started_s is not None else started,
                cache_source=cache_source,
                ssd_cache_hit=ssd_cache_hit,
                ssd_cached_tokens=ssd_cached_tokens,
                ssd_restore_s=ssd_restore_s,
                ssd_suffix_tokens=len(suffix),
                reread=(
                    reread(restore_point, "ssd" if ssd_cache_hit else cache_source)
                    if reread is not None and chunk_callback is not None and suffix
                    else None
                ),
            )
            if not suffix:
                entry.hits += 1
                entry.last_access_s = time.time()
                repage_time = _maybe_repage_target_prefill_cache(rt, cache)
                served = True
                return PromptState(
                    trunk_cache=cache,
                    logits=logits[:, -1, :],
                    hidden=hidden[:, -1:, :] if hidden is not None else None,
                    committed_mtp_cache=mtp_history_cache,
                    token_prefix=as_token_tuple(prompt_ids),
                    prompt_eval_time_s=repair_time + repage_time,
                    cache_restore_time_s=total_cache_restore_time_s,
                    mtp_history_policy=mtp_history_policy,
                    cached_tokens=restore_point,
                    suffix_tokens=0,
                    cache_hit=True,
                    cache_source=cache_source,
                    ssd_cache_hit=ssd_cache_hit,
                    ssd_cached_tokens=ssd_cached_tokens,
                    ssd_restore_s=ssd_restore_s,
                    restore_mode=restore_kind,
                    gdn_boundaries=inherited_boundaries,
                    restore_served=served_truth,
                )
            # This lane has always shaped an image prompt's suffix prefill like
            # a text one's (the ladder), so its sink keeps cutting forwards;
            # an image prompt keeps no checkpoint inside an image, as in the
            # cold and exact lanes.
            suffix_boundary_sink: list[tuple[int, Any, Any]] | None = (
                _checkpoint_sink(
                    inherited_boundaries,
                    session_bank=session_bank,
                    prompt_len=len(prompt_ids),
                    restore_point=restore_point,
                    stable_prefix_len=stable_prefix_len,
                    image_spans=checkpoint_image_spans,
                    system_end=_system_prompt_end(rt, prompt_ids),
                    turn_start=_user_turn_start(rt, prompt_ids),
                )
                if _gdn_boundary_capture_enabled()
                else None
            )
            if vision_splice is not None:
                # #296: this lane was vision-blind — with no splice the suffix
                # forwarded image-pad ids as plain tokens and the image rows
                # never reached the KV (silent wrong answers after a warm
                # restore). Rows for pads inside the restored prefix are already
                # baked into that KV; the suffix consumes strictly after them.
                # A restore may now resume past whole images, so the cursor
                # skips their rows; the unconsumed-rows assert downstream stays
                # a live guard.
                pad_id = int(vision_splice.image_pad_token_id)
                vision_splice.cursor = sum(
                    1 for token in prompt_ids[:restore_point] if token == pad_id
                )
            # This candidate is served: no later one will be tried.
            pending.clear()
            # A candidate the SSD tier decoded is this request's own copy, and
            # its state now sits in ``cache`` (the restore cloned it up to the
            # restore point): let it go so the suffix prefill does not run next
            # to a second copy. A RAM entry stays with the bank, which keeps
            # its hits.
            banked = None if ssd_cache_hit else entry
            entry = None
            suffix_logits, suffix_hidden, suffix_time, mtp_history_time = (
                _prefill_restored_prompt_suffix(
                    rt,
                    restored,
                    suffix,
                    base_hidden_variant=base_hidden_variant,
                    mtp_hidden_variant=mtp_hidden_variant,
                    mtp_history_policy=mtp_history_policy,
                    abort_check=abort_check,
                    chunk_callback=chunk_callback,
                    tokens_total=len(prompt_ids),
                    cached_tokens=restore_point,
                    chunk_started_s=chunk_started_s,
                    gdn_boundary_sink=suffix_boundary_sink,
                    stable_prefix_len=stable_prefix_len,
                    vision_splice=vision_splice,
                    # The whole prompt, so the PLE lookahead's worker rebuilds
                    # each suffix chunk's n-gram history from the same tokens the
                    # restored state cache holds.
                    plan_ids=prompt_ids,
                )
            )
            if banked is not None:
                banked.hits += 1
                banked.last_access_s = time.time()
            served = True
            return PromptState(
                trunk_cache=cache,
                logits=suffix_logits,
                hidden=suffix_hidden,
                committed_mtp_cache=mtp_history_cache,
                token_prefix=as_token_tuple(prompt_ids),
                prompt_eval_time_s=repair_time + suffix_time + mtp_history_time,
                prompt_mtp_history_time_s=mtp_history_time,
                cache_restore_time_s=total_cache_restore_time_s,
                mtp_history_policy=mtp_history_policy,
                cached_tokens=restore_point,
                suffix_tokens=len(suffix),
                cache_hit=True,
                cache_source=cache_source,
                ssd_cache_hit=ssd_cache_hit,
                ssd_cached_tokens=ssd_cached_tokens,
                ssd_restore_s=ssd_restore_s,
                restore_mode=restore_kind,
                gdn_boundaries=(
                    suffix_boundary_sink
                    if suffix_boundary_sink is not None
                    else inherited_boundaries
                ),
                restore_served=served_truth,
            )
        finally:
            if lease_back is not None and not served:
                lease_back.give_back()
    _note_near_prefix_miss(session_bank, first_reject)
    return None


def _small_suffix_fused_max() -> int:
    """Suffix length at or below which restored-prefix prefill fuses into one
    forward (kvcache-v2). 0 disables the fast path."""
    raw = os.environ.get("MTPLX_SMALL_SUFFIX_FUSED_MAX", "512")
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 512


def _gdn_boundary_capture_enabled() -> bool:
    """Interior recurrent boundary capture during cold prefill (kvcache-v2)."""
    raw = str(os.environ.get("MTPLX_GDN_BOUNDARY_CAPTURE", "1")).strip().lower()
    return raw not in {"0", "false", "off", "no"}


def _gdn_boundary_tail_interval() -> int:
    """Sub-chunk capture grid for the final prefill chunk (0 disables).

    Agent/RAG divergence concentrates near the prompt tail, so the last chunk
    gets a finer boundary grid than the chunk-edge default; 256 keeps the
    worst-case boundary→match re-prefill to a few hundred ms.
    """
    raw = os.environ.get("MTPLX_GDN_BOUNDARY_TAIL_INTERVAL", "256")
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 256


def _cache_has_recurrent_entries(cache: list[Any] | None) -> bool:
    from .cache_state import _is_trimmable

    return any(not _is_trimmable(entry) for entry in (cache or []))


def _sink_admits(sink: Any, position: int) -> bool:
    """Whether a checkpoint at ``position`` belongs in ``sink`` at all (an
    image prompt's sink takes none past its first image). Plain lists take
    every position."""

    admits = getattr(sink, "admits", None)
    return True if admits is None else bool(admits(int(position)))


def _sink_cuts_forwards(sink: Any) -> bool:
    """Whether the prefill may end forwards or add in-forward captures for
    this sink. False for image prompts' sinks: they record only where the
    forwards already end, so their prefill is unchanged."""

    return bool(getattr(sink, "cuts_forwards", True))


def _retain_boundary_sink(sink: list) -> None:
    """Trim a checkpoint list to its anchors and byte budget (see
    ``mtplx.checkpoint_anchors``). A plain list, one built outside
    ``restore_or_prefill_prompt_state``, keeps the anchors its positions
    alone determine within the default budget."""

    if isinstance(sink, CheckpointSink):
        sink.retain()
        return
    sink[:] = retain_checkpoints(
        sink, AnchorPlan(tail_backoff=_gdn_boundary_tail_backoff())
    )


_NO_MARKERS_YET = object()


def _chatml_system_markers(rt: Any) -> tuple[int, tuple[int, ...]] | None:
    """``(<|im_start|> id, ids of "system")`` for this runtime's tokenizer,
    read once and kept on the runtime; None when it has no ChatML markers
    (Gemma, a test double): the capability is absent, nothing failed."""

    markers = getattr(rt, "_mtplx_chatml_system_markers", _NO_MARKERS_YET)
    if markers is not _NO_MARKERS_YET:
        return markers
    markers = None
    tokenizer = getattr(rt, "tokenizer", None)
    try:
        start = tokenizer.convert_tokens_to_ids("<|im_start|>")
        system = tuple(tokenizer.encode("system", add_special_tokens=False))
        if (
            isinstance(start, int)
            and start >= 0
            and system
            and tokenizer.convert_ids_to_tokens(start) == "<|im_start|>"
        ):
            markers = (int(start), system)
    except (AttributeError, TypeError, KeyError, ValueError):
        markers = None
    try:
        setattr(rt, "_mtplx_chatml_system_markers", markers)
    except AttributeError:
        pass
    return markers


def _system_prompt_end(rt: Any, prompt_ids: Sequence[int]) -> int | None:
    """``system_segment_end`` of a prompt that opens with a ChatML system
    turn (its role read with this runtime's tokenizer): where its prefill
    records the checkpoint a new session of the same client, a subagent or
    a compacted conversation resumes from. None for any other prompt."""

    markers = _chatml_system_markers(rt)
    if markers is None or len(prompt_ids) < 2:
        return None
    start, system = markers
    if int(prompt_ids[0]) != start or tuple(
        int(token) for token in prompt_ids[1 : 1 + len(system)]
    ) != system:
        return None
    return system_segment_end(prompt_ids)


def _user_turn_start(rt: Any, prompt_ids: Sequence[int]) -> int | None:
    """``user_turn_start`` of this prompt, with the chat markers read once from
    this runtime's tokenizer and registered for the session bank (which has
    no tokenizer). None for a tokenizer without ChatML user and tool-result
    markers: the capability is absent, nothing failed."""

    markers = getattr(rt, "_mtplx_chatml_turn_markers", _NO_MARKERS_YET)
    if markers is _NO_MARKERS_YET:
        markers = None
        tokenizer = getattr(rt, "tokenizer", None)
        try:
            start = tokenizer.convert_tokens_to_ids("<|im_start|>")
            tool = tokenizer.convert_tokens_to_ids("<tool_response>")
            user = tuple(int(t) for t in tokenizer.encode("user\n", add_special_tokens=False))
            assistant = tuple(
                int(t) for t in tokenizer.encode("assistant\n", add_special_tokens=False)
            )
            if (
                isinstance(start, int)
                and isinstance(tool, int)
                and start >= 0
                and tool >= 0
                and user
                and assistant
                and tokenizer.convert_ids_to_tokens(start) == "<|im_start|>"
                and tokenizer.convert_ids_to_tokens(tool) == "<tool_response>"
            ):
                markers = (int(start), user, assistant, int(tool))
        except (AttributeError, TypeError, KeyError, ValueError):
            markers = None
        try:
            setattr(rt, "_mtplx_chatml_turn_markers", markers)
        except AttributeError:
            pass
    if markers is None:
        return None
    if turn_markers() != markers:
        configure_turn_markers(markers)
    return user_turn_start(prompt_ids)


def _mandatory_prefill_edges(
    stable_prefix_len: int | None,
    sink: Any,
    *,
    cached_tokens: int = 0,
    length: int,
) -> tuple[int, ...]:
    """The chunk edges a prefill of ``length`` tokens after ``cached_tokens``
    must cut (or record in-forward), relative to its start: the stable
    prompt-prefix edge and the end of the system prompt, each only when it
    falls strictly inside the prefill and the sink shapes its forwards."""

    if sink is None or not _sink_cuts_forwards(sink):
        return ()
    edges: set[int] = set()
    system_end = getattr(getattr(sink, "plan", None), "system_end", None)
    for edge in (stable_prefix_len, system_end):
        if edge is None:
            continue
        relative = int(edge) - int(cached_tokens)
        if 0 < relative < int(length):
            edges.add(relative)
    return tuple(sorted(edges))


def _checkpoint_sink(
    records: Any,
    *,
    session_bank: Any,
    prompt_len: int,
    restore_point: int | None = None,
    stable_prefix_len: int | None = None,
    ceiling: int | None = None,
    image_spans: Sequence[tuple[int, int]] = (),
    cuts_forwards: bool = True,
    system_end: int | None = None,
    turn_start: int | None = None,
) -> CheckpointSink:
    """The checkpoint list one prefill fills, with everything its retention
    needs known up front: the prompt end, the restore point, the stable edge,
    the end of the system prompt (``_system_prompt_end``), the ceiling, an
    image prompt's image spans and the session bank's byte budget."""

    sink = CheckpointSink(
        records or (),
        plan=AnchorPlan(
            budget_bytes=getattr(session_bank, "checkpoint_budget_bytes", None),
            prompt_end=max(0, int(prompt_len) - 1),
            tail_backoff=_gdn_boundary_tail_backoff(),
            restore_point=None if restore_point is None else int(restore_point),
            stable_prefix=(
                None if stable_prefix_len is None else int(stable_prefix_len)
            ),
            ceiling=None if ceiling is None else int(ceiling),
            image_spans=tuple(
                (int(start), int(end)) for start, end in (image_spans or ())
            ),
            system_end=None if system_end is None else int(system_end),
            turn_start=None if turn_start is None else int(turn_start),
        ),
        cuts_forwards=cuts_forwards,
    )
    sink.retain()
    return sink


def _capture_gdn_boundary(
    sink: list[tuple[int, Any, Any]] | None,
    tokens_done: int,
    cache: list[Any],
    hidden_last: Any | None = None,
) -> None:
    """Append a recurrent-only snapshot at `tokens_done`, then keep the anchors.

    `hidden_last` is the base hidden state of token `tokens_done - 1` when the
    producing chunk computed hidden (MTP streaming prefill). Restores use it to
    resume committed MTP history at the boundary WITHOUT a seed re-forward —
    re-running token b-1 through the model would advance the recurrent state a
    second time and break exactness (temp-0 divergence, found 2026-07-03).

    Snapshot cost is MB-scale per boundary (conv tail + GDN matrix state), so
    the list is trimmed after every capture to its explicit anchors within the
    byte budget (``mtplx.checkpoint_anchors``). The repeated geometric
    thinning it replaces re-ranked every record against the newest one and
    eroded the middle (a 16,371-token match restored at 4,096, 2026-09-29).
    A position the sink does not admit (past an image prompt's first image)
    is not snapshotted at all.

    A record the retention keeps is materialized here when a cache entry
    says its state is cut from a wider buffer (``materialize_checkpoints``).
    Its arrays are lazy clones, and a clone left lazy holds the buffer it was
    cut from until something reads it: on Inkling 2 Mini a window visit's
    state is the last 1,024 rows of a 1,535-row prefill buffer, so each kept
    record pinned 0.25 GB instead of the 0.18 GB it copies, and the eight kept
    records were 1.7 GB of a 4K prompt read (21 November, Bare Speed through
    `mtplx serve`). A whole-array state (GDN) stays lazy, as before.
    """
    if sink is None or tokens_done < 1:
        return
    if not _sink_admits(sink, tokens_done):
        return
    try:
        hidden_leaf = None
        if hidden_last is not None:
            hidden_leaf = detach_array_leaf(hidden_last, mode="contiguous_eval")
        record = (int(tokens_done), snapshot_untrimmable_cache(cache), hidden_leaf)
        sink.append(record)
        _retain_boundary_sink(sink)
        if any(kept is record for kept in sink) and any(
            bool(getattr(entry, "materialize_checkpoints", False)) for entry in (cache or ())
        ):
            arrays = _tree_mx_arrays(getattr(record[1], "states", None))
            if arrays:
                mx.eval(*arrays)
    except Exception:
        # Boundary capture is an accelerator for future restores; never let it
        # break the cold prefill that is running right now.
        pass


def _ensure_post_image_prompt_end_boundary(
    boundaries: Any,
    *,
    runtime: Any,
    trunk_cache: Any,
    hidden: Any,
    prompt_len: int,
    image_spans: Sequence[tuple[int, int]],
    session_bank: Any,
    cuts_forwards: bool,
    keep_checkpoints: bool,
    restore_point: int | None = None,
    stable_prefix_len: int | None = None,
    system_end: int | None = None,
    turn_start: int | None = None,
) -> list[Any]:
    """Synthesize a clean post-image prompt-end boundary on hybrid copying stores.

    When ``one_copy_store(runtime)`` is False and ``cuts_forwards`` is False
    (image turns do not inject extra chunk cuts into prefill), a short caption
    or an image ending near ``prompt_len`` can finish without any chunk
    boundary landing in ``[last_image_end, prompt_len]``. Without a boundary at
    or past ``last_image_end``, multi-turn image sessions lose their post-image
    prefix cache on the next turn. Synthesizing one prompt-end boundary from
    the already-evaluated final prefill state closes that gap without cutting
    any prefill forward.
    """
    existing = list(boundaries or ())
    prompt_len = int(prompt_len)
    if (
        not keep_checkpoints
        or cuts_forwards
        or prompt_len <= 0
        or not image_spans
        or one_copy_store(runtime)
        or not _cache_has_recurrent_entries(trunk_cache)
    ):
        return existing

    normalized_spans = tuple((int(s), int(e)) for s, e in image_spans)
    last_image_end = max(end for _start, end in normalized_spans)
    if last_image_end > prompt_len:
        return existing
    if any(last_image_end <= int(record[0]) <= prompt_len for record in existing):
        return existing

    try:
        hidden_leaf = None
        if hidden is not None:
            hidden_slice = (
                hidden[:, -1:, :]
                if getattr(hidden, "ndim", 0) == 3 and int(hidden.shape[1]) > 1
                else hidden
            )
            hidden_leaf = detach_array_leaf(hidden_slice, mode="contiguous_eval")
        record = (prompt_len, snapshot_untrimmable_cache(trunk_cache), hidden_leaf)
        prompt_end_pos = max(0, prompt_len - 1)
        tail_backoff = _gdn_boundary_tail_backoff()
        if prompt_end_pos - tail_backoff < last_image_end <= prompt_len:
            prompt_end_pos = prompt_len
            tail_backoff = 0
        plan = AnchorPlan(
            budget_bytes=getattr(session_bank, "checkpoint_budget_bytes", None),
            prompt_end=prompt_end_pos,
            tail_backoff=tail_backoff,
            restore_point=None if restore_point is None else int(restore_point),
            stable_prefix=(
                None if stable_prefix_len is None else int(stable_prefix_len)
            ),
            image_spans=normalized_spans,
            system_end=None if system_end is None else int(system_end),
            turn_start=None if turn_start is None else int(turn_start),
        )
        retained = retain_checkpoints([*existing, record], plan)
        if any(kept is record for kept in retained) and any(
            bool(getattr(entry, "materialize_checkpoints", False))
            for entry in (trunk_cache or ())
        ):
            arrays = _tree_mx_arrays(getattr(record[1], "states", None))
            if arrays:
                mx.eval(*arrays)
        return retained
    except Exception:
        return existing


def _gdn_boundary_tail_layout() -> str:
    """``geometric`` (default) or ``dense`` (the layout through 2.11.3).

    The dense layout cut the WHOLE final chunk into ``tail_interval`` pieces:
    eight 256-row forwards behind every cold prompt at the default chunk, and
    the entire prompt when the chunk is wider than the prompt.  Measured on
    Flash-Next (M5 Max, 2026-09-18): a 256-row forward runs at about 750
    tok/s against 1,720 for a 2,048-row one, so a 4K prompt spent 2.6 s of
    its 3.7 s in that tail, and widening the chunk made prefill slower.  The
    boundary list keeps only a few anchors within its byte budget
    (``mtplx.checkpoint_anchors``), so most of what the dense grid captured
    was dropped again.
    """

    raw = (os.environ.get("MTPLX_GDN_BOUNDARY_TAIL_LAYOUT") or "").strip().lower()
    return "dense" if raw == "dense" else "geometric"


def _gdn_boundary_tail_min_rung() -> int:
    """Narrowest span the tail ladder may create behind the nearest boundary.

    Measured on Flash-Next (M5 Max, 2026-09-18, 4K context): a 2,048-row
    forward runs at 1,763 tok/s, 1,024 rows at 1,508, 512 at 1,199 and 256 at
    842, so every rung narrower than 1,024 rows costs a cold prompt about
    0.15 s and buys a restore point only a mid-tail edit can use.  The rung
    nearest the prompt end (the one an agent turn restores from) is exempt.
    """

    raw = os.environ.get("MTPLX_GDN_BOUNDARY_TAIL_MIN_RUNG", "1024")
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return 1024


def _gdn_boundary_tail_backoff() -> int:
    """How far before the prompt end the nearest boundary sits (0 = old grid).

    The next turn of an agent session diverges from this prompt a few tokens
    before its end (the generation prompt is re-rendered as the assistant
    turn), so the closer this boundary is, the less the warm turn re-prefills:
    64 tokens instead of up to 256 on the interval grid.  It also shortens the
    one narrow forward every cold prompt still pays (64 rows cost about
    0.15 s on Flash-Next, 220 to 256 rows about 0.30 s).  The rung it places
    is the prompt-end anchor ``mtplx.checkpoint_anchors`` keeps first, which
    owns the parse so the session bank reads the same value.
    """

    return default_tail_backoff()


def _geometric_tail_edges(
    start: int,
    end: int,
    tail_interval: int,
    min_rung: int | None = None,
    backoff: int | None = None,
) -> list[int]:
    """Boundary positions inside the final chunk ``[start, end)``, ascending.

    ``top`` is the nearest boundary to the prompt end: ``end - backoff``, or,
    with a backoff of 0 or a chunk too short for it, the last point of the
    chunk's own ``interval`` grid below ``end`` (the dense layout's final
    boundary).  It is never further from the prompt end than the dense
    grid's.  Behind it the
    edges sit at ``top - (2**k - 1) * rung``, ``rung`` being the minimum rung
    width rounded up to the interval grid: their distances from the prompt
    end fall one into each power-of-two bucket, so a mid-tail edit finds a
    rung near it while the budget keeps them (the top edge is the prompt-end
    anchor ``mtplx.checkpoint_anchors`` always keeps first).  The deepest
    edge is dropped while
    the span in front of it would be narrower than the one behind it, so
    widths only shrink toward the prompt end and the wide part of the chunk
    stays wide.
    """

    if min_rung is None:
        min_rung = _gdn_boundary_tail_min_rung()
    if backoff is None:
        backoff = _gdn_boundary_tail_backoff()
    rung = -(-max(int(min_rung), tail_interval) // tail_interval) * tail_interval
    top = start + ((end - 1 - start) // tail_interval) * tail_interval
    if top - start < tail_interval:
        return []
    if 0 < backoff < end - top and end - backoff - start >= tail_interval:
        top = end - backoff
    edges = [top]
    reach = rung
    while top - reach - start >= rung:
        edges.append(top - reach)
        reach = 2 * reach + rung
    edges.sort()
    while len(edges) >= 2 and edges[0] - start < edges[1] - edges[0]:
        edges.pop(0)
    return edges


def _prefill_spans_with_tail_grid(
    token_count: int,
    *,
    tail_interval: int,
    mandatory_edges: tuple[int, ...] = (),
    chunk_size: int | None = None,
) -> list[tuple[int, int]]:
    spans = list(
        _iter_prefill_chunk_spans(
            token_count,
            chunk_size=chunk_size,
            max_chunk_size=chunk_size,
        )
    )
    if not spans or tail_interval <= 0:
        return _split_spans_at(spans, mandatory_edges)
    start, end = spans[-1]
    if end - start <= tail_interval:
        return _split_spans_at(spans, mandatory_edges)
    refined = spans[:-1]
    if _gdn_boundary_tail_layout() == "dense":
        cursor = start
        while cursor < end:
            refined.append((cursor, min(end, cursor + tail_interval)))
            cursor += tail_interval
        return _split_spans_at(refined, mandatory_edges)
    cursor = start
    for edge in _geometric_tail_edges(start, end, tail_interval):
        refined.append((cursor, edge))
        cursor = edge
    refined.append((cursor, end))
    return _split_spans_at(refined, mandatory_edges)


def _gdn_boundary_inforward_enabled() -> bool:
    """Record tail boundaries INSIDE the last wide forward instead of ending a
    forward at each of them.  On by default; ``MTPLX_GDN_BOUNDARY_INFORWARD=0``
    restores the ladder.

    On Flash-Next every forward of 64 rows or more reads nearly all 512
    experts of every layer once, about 0.1 s whatever its width (M5 Max,
    2026-09-18: 64 rows 0.17 to 0.26 s, 1,024 rows 0.69 to 1.28 s), and the
    tail ladder puts two of them behind every cold prompt and one behind every
    warm agent turn.  Through the daemon (M5 Max, 2026-09-22, off/on/on/off)
    a cold 4,061-token prompt prefills in 2.79 to 2.81 s against 3.06 to
    3.10 s.  The boundary POSITIONS are the ladder's, so restores,
    retention and the bank see the same records; what changes is the chunk
    layout of the last chunk, which is the rounding class every chunk-layout
    change is in (the recurrent state at p now comes from the wide forward's
    own arithmetic, exactly as the KV rows before p do).
    """

    return not _env_falsey("MTPLX_GDN_BOUNDARY_INFORWARD")


def _resolve_inforward_boundary_hooks(rt: Any, *, vision_splice: Any = None):
    """``(scope, take)`` when this request may capture in-forward, else None.

    The two hooks live on the family's text model (found the way the PLE
    lookahead is).  A family without them keeps the ladder.  Image requests
    keep the ladder too: their restore rules are keyed on the image span and
    were proven against forwards that END at the boundary.
    """

    if vision_splice is not None or not _gdn_boundary_inforward_enabled():
        return None
    scope = _resolve_ple_lookahead_hook(rt, "boundary_capture_scope")
    take = _resolve_ple_lookahead_hook(rt, "take_boundary_captures")
    if scope is None or take is None:
        return None
    return scope, take


def _prefill_boundary_plan(
    token_count: int,
    *,
    capture_boundaries: bool,
    inforward: bool,
    tail_interval: int,
    mandatory_edges: tuple[int, ...] = (),
    chunk_size: int | None = None,
) -> tuple[list[tuple[int, int]], tuple[int, ...]]:
    """``(spans to forward, boundary positions to record inside them)``.

    One owner for the three prefill loops.  Without boundary capture it is
    the plain chunk grid.  With it, the boundary positions are ALWAYS the
    span ends of the tail ladder (geometric or dense, plus the mandatory
    edges); the only question is whether the forwards are cut there
    (``inforward`` false: the ladder itself, no interior positions) or stay
    the plain chunks with those positions recorded inside them.
    """

    if not capture_boundaries:
        return list(_iter_prefill_chunk_spans(token_count, chunk_size=chunk_size)), ()
    ladder = _prefill_spans_with_tail_grid(
        token_count,
        tail_interval=tail_interval,
        mandatory_edges=mandatory_edges,
        chunk_size=chunk_size,
    )
    if not inforward:
        return ladder, ()
    plain = list(_iter_prefill_chunk_spans(token_count, chunk_size=chunk_size))
    plain_ends = {int(end) for _start, end in plain}
    interior = tuple(
        sorted(int(end) for _start, end in ladder if int(end) not in plain_ends)
    )
    return plain, interior


def _prefill_eval_recurrent_state_enabled() -> bool:
    """``MTPLX_PREFILL_EVAL_RECURRENT_STATE=0`` restores the old eval set."""

    return not _env_falsey("MTPLX_PREFILL_EVAL_RECURRENT_STATE")


def _recurrent_state_leaves(cache: list[Any] | None) -> list[mx.array]:
    """The recurrent entries' state arrays, to be named in the chunk's eval.

    A GDN layer leaves ``cache[0] = contiguous(pre_conv_stream[:, -3:, :])``
    behind.  The prefill loops evaluated only the chunk's hidden states, so
    that 3-row copy stayed LAZY and kept its parent alive: the whole chunk's
    pre-conv stream, ``[1, rows + 3, conv_dim]``.  On Flash-Next that is
    84 MB per GDN layer at 4,096 rows, 3.1 GB over 36 layers and the PLE
    window (1.5 GB at 2,048 rows, 6.2 GB at 8,192), held until the NEXT
    chunk's graph reaches that layer, so nearly all of it sits under the next
    chunk's first attention layer and under the MTP-history pass.  Naming the
    states in the same eval runs the copies while their parents are being
    freed anyway.  Same graph, same kernels, a larger eval set: bit-identical.
    """

    if not cache or not _prefill_eval_recurrent_state_enabled():
        return []
    from .cache_state import _is_trimmable

    leaves: list[mx.array] = []
    for entry in cache:
        if entry is None or _is_trimmable(entry):
            continue
        # The recurrent containers (mlx-lm's ArraysCache and the owned
        # variant) hold their leaves in a plain ``cache`` list.  Anything
        # else that refuses to trim is left alone: reading an unknown
        # container's ``state`` property can itself be work.
        slots = getattr(entry, "cache", None)
        if isinstance(slots, list):
            leaves.extend(leaf for leaf in slots if isinstance(leaf, mx.array))
    return leaves


def _boundary_snapshot_from_capture(
    cache: list[Any], states: list[Any]
) -> CacheSnapshot | None:
    """A boundary snapshot laid out exactly like ``snapshot_untrimmable_cache``.

    ``states`` is one in-forward capture: a state list per recurrent entry,
    None for the entries that roll back by trimming.  None when the capture
    does not cover every recurrent entry, so a partial capture can never
    become a boundary.
    """

    from .cache_state import _clone_tree, _is_trimmable

    if len(states) != len(cache):
        return None
    snapshot_states: list[Any] = []
    meta_states: list[Any] = []
    for entry, state in zip(cache, states):
        if _is_trimmable(entry):
            snapshot_states.append(None)
            meta_states.append(None)
            continue
        if state is None:
            return None
        snapshot_states.append(list(state))
        meta_states.append(_clone_tree(getattr(entry, "meta_state", None)))
    return CacheSnapshot(states=tuple(snapshot_states), meta_states=tuple(meta_states))


def _append_gdn_boundary_record(
    sink: list[tuple[int, Any, Any]],
    tokens_done: int,
    snapshot: CacheSnapshot,
    hidden_leaf: Any | None,
) -> None:
    """Append one boundary record and keep the anchors (see
    ``_capture_gdn_boundary``)."""

    if not _sink_admits(sink, tokens_done):
        return
    sink.append((int(tokens_done), snapshot, hidden_leaf))
    _retain_boundary_sink(sink)


def _record_inforward_gdn_boundary(
    sink: list[tuple[int, Any, Any]],
    cache: list[Any],
    states: list[Any],
    *,
    position: int,
    row: int,
    hidden_chunk: Any | None,
) -> bool:
    """Bank ONE in-forward capture; False when it does not cover every
    recurrent entry.

    The boundary at row ``row`` of the forward sits at prompt position
    ``position`` and its hidden state is the chunk's row ``row - 1``: the same
    leaf the ladder takes from the last row of a forward that ends there.
    """

    snapshot = _boundary_snapshot_from_capture(cache, states)
    if snapshot is None:
        return False
    hidden_leaf = None
    if hidden_chunk is not None:
        hidden_leaf = detach_array_leaf(
            hidden_chunk[:, row - 1 : row, :], mode="contiguous_eval"
        )
    _append_gdn_boundary_record(sink, position, snapshot, hidden_leaf)
    return True


@contextlib.contextmanager
def _inforward_capture_scope(
    hooks: Any, edges: tuple[int, ...], start: int, end: int
):
    """Arm the model for the boundary positions strictly inside ``[start, end)``.

    Yields the row offsets asked for (empty when nothing is armed, which is
    every forward of every request while the switch is off).
    """

    rows = (
        tuple(int(edge) - int(start) for edge in edges if start < edge < end)
        if hooks is not None
        else ()
    )
    if not rows:
        yield ()
        return
    with hooks[0](rows):
        yield rows


def _eval_prefill_chunk(
    logits_chunk: Any, hidden_chunk: Any, cache: Any, captured: dict | None = None
) -> None:
    """The one blocking eval of a prefill chunk's trunk forward.

    Roots: whatever the forward returned, the in-forward boundary captures
    (they are slices of streams this eval is about to free), and the
    recurrent entries' states (see ``_recurrent_state_leaves``).  A cache-only
    forward returns nothing, so the whole cache is the root set, as before.
    """

    roots = [value for value in (logits_chunk, hidden_chunk) if value is not None]
    extra = _tree_mx_arrays(captured) if captured else []
    if roots:
        _eval(*roots, *extra, *_recurrent_state_leaves(cache), _caller_depth=2)
        return
    if extra:
        _eval(*extra, _caller_depth=2)
    _eval_cache_roots(cache)


def _bank_inforward_boundaries(
    rt: Any,
    sink: list[tuple[int, Any, Any]] | None,
    cache: list[Any],
    captured: dict,
    rows: tuple[int, ...],
    *,
    span_start: int,
    position_base: int,
    hidden_chunk: Any | None,
) -> int:
    """Bank one forward's captures; a miss is counted and named, never silent.

    Like ``_capture_gdn_boundary`` this never breaks the prefill that is
    running: a boundary is an accelerator for a LATER turn.  Unlike it, a
    failure lands on the demotion ledger (``/health``, the request log,
    ``mtplx doctor``) with its reason, because a lost boundary is a slower
    warm turn somebody will ask about.
    """

    if not rows or sink is None:
        return 0
    reason = "the model returned no complete capture for a requested row"
    banked = 0
    # Ascending, so the sink stays in position order and sees the records in
    # the order the ladder appends them.
    for row in sorted(int(row) for row in rows):
        states = (captured or {}).get(row)
        if states is None:
            continue
        try:
            if _record_inforward_gdn_boundary(
                sink,
                cache,
                states,
                position=int(position_base) + int(span_start) + row,
                row=row,
                hidden_chunk=hidden_chunk,
            ):
                banked += 1
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
    if banked:
        _runtime_count(rt, "prefill_inforward_boundary_captures", banked)
    if banked < len(rows):
        _note_demotion(
            "inforward_boundary_capture_missed", reason, count=len(rows) - banked
        )
    return banked


def _inherited_gdn_boundaries(
    entry: Any, restore_point: int, *, budget_bytes: int | None = None
) -> list:
    """Boundaries carried over from a restored SessionBank entry.

    A boundary record (position, recurrent snapshot[, hidden]) describes the
    token PREFIX up to `position`. After a restore at `restore_point`, every
    record at or before that point still describes the identical prefix of
    the new request, so the entry banked for this request can reuse them
    verbatim. Without inheritance, entries produced by warm (restored-suffix)
    prefills carried NO boundaries — the boundary-true block restore then
    failed closed on them and every mid-loop agent round fell back to the
    last completed postcommit (measured 2026-07-04: rounds pinned at a stale
    6.5k prefix while prompts grew to 12.5k, and the follow-up turn went
    fully cold with `no_snapshot_coverage`).

    The inherited set keeps its anchors under ``budget_bytes`` (the session
    bank's checkpoint budget; None keeps the default count). It protects the
    restore point (the prefill that follows protects its own prompt end): it
    sits at the previous prompt's end, where a later turn may diverge again,
    and the grid covers everything before it; and the end of the system
    prompt, read from the entry's tokens, where a new session resumes. A set
    already within the budget is kept whole. Re-thinning here was the second
    site that hollowed out mid-prefix coverage on clone/lease chains.
    """
    records = list(getattr(entry, "gdn_boundaries", None) or [])
    kept = [record for record in records if int(record[0]) <= int(restore_point)]
    if not kept:
        return []
    token_ids = getattr(entry, "token_ids", None)
    from mtplx.vision.splice import image_key_runs

    return retain_checkpoints(
        kept,
        AnchorPlan(
            budget_bytes=budget_bytes,
            prompt_end=int(restore_point),
            tail_backoff=0,
            restore_point=int(restore_point),
            image_spans=tuple(image_key_runs(token_ids)) if token_ids else (),
            system_end=system_segment_end(token_ids) if token_ids else None,
            turn_start=(
                user_turn_start(token_ids, limit=int(restore_point)) if token_ids else None
            ),
        ),
    )


def _accepts_keyword(fn: Any, name: str) -> bool:
    """Whether ``fn`` takes keyword ``name`` (detected once, never by retry)."""

    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _accepts_served_out(fn: Any) -> bool:
    """Feature-detect the passive-probe ``served_out`` kwarg.

    Detection happens ONCE, before any call — never a blanket
    TypeError-retry around the restore itself, which could re-execute a
    partially completed restore (for example after a consumed live lease)
    and would mask internal TypeErrors.
    """
    try:
        return "served_out" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _prefill_store_result(
    entry: Any,
    *,
    suffix_tokens: int,
    elapsed_s: float,
    mtp_snapshot_elapsed_s: float,
    put_elapsed_s: float,
    put_timing: dict[str, object],
) -> dict[str, object]:
    # SessionBank.put legitimately returns None (oversized/skipped snapshot);
    # "stored" must reflect that return, never assume success.
    return {
        "stored": entry is not None,
        "reason": (
            "committed_prefill_prefix"
            if entry is not None
            else "sessionbank_snapshot_skipped"
        ),
        "suffix_tokens": int(suffix_tokens),
        "elapsed_s": float(elapsed_s),
        "mtp_snapshot_elapsed_s": float(mtp_snapshot_elapsed_s),
        "put_elapsed_s": float(put_elapsed_s),
        "put_timing": put_timing,
    }


def _store_on_prefill_env_enabled() -> bool:
    """Default ON (2026-07-02 A/B: agent turn-2 TTFT 40s -> 1.3s, e2e 1.7 ->
    33.6 tok/s at 25k ctx; cost is one bank snapshot copy on large cold
    prefills). MTPLX_SESSION_STORE_ON_PREFILL=0 is the kill switch."""
    raw = str(os.environ.get("MTPLX_SESSION_STORE_ON_PREFILL", "1")).strip().lower()
    return raw not in {"0", "false", "off", "no"}


def _store_on_prefill_min_suffix() -> int:
    raw = os.environ.get("MTPLX_SESSION_STORE_ON_PREFILL_MIN_SUFFIX", "1024")
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return 1024


def _debug_prefix_divergence(rt: MTPLXRuntime, prompt_ids: list[int], session_bank: Any) -> None:
    """Env-gated diagnostic: report where the prompt diverges from each bank entry.

    For every bank entry that shares a non-trivial prefix with the incoming
    prompt but is not a clean prefix of it, print the first divergent token
    index plus decoded context on both sides. Debug-only (MTPLX_DEBUG_PREFIX_DIVERGENCE).
    """
    try:
        entries = list(getattr(session_bank, "_entries", {}).values())
        tokenizer = getattr(rt, "tokenizer", None)
        prompt = list(int(t) for t in prompt_ids)

        def _decode(ids: list[int]) -> str:
            if tokenizer is None:
                return str(ids)
            try:
                return tokenizer.decode(ids)
            except Exception:
                return str(ids)

        rows = []
        for entry in entries:
            toks = list(entry.token_ids)
            n = min(len(toks), len(prompt))
            i = 0
            while i < n and toks[i] == prompt[i]:
                i += 1
            rows.append((i, len(toks), toks))
        rows.sort(key=lambda r: -r[0])
        for matched, entry_len, toks in rows[:3]:
            if matched >= min(entry_len, len(prompt)):
                print(
                    f"[mtplx] prefix-diverge: entry_len={entry_len} clean prefix (matched={matched})",
                    file=sys.stderr,
                )
                continue
            lo = max(0, matched - 24)
            print(
                f"[mtplx] prefix-diverge: entry_len={entry_len} matched={matched} "
                f"prompt_len={len(prompt)}\n"
                f"  entry [{lo}:{matched + 40}]: "
                f"{_decode(toks[lo:matched + 40])!r}\n"
                f"  prompt[{lo}:{matched + 40}]: "
                f"{_decode(prompt[lo:matched + 40])!r}",
                file=sys.stderr,
            )
    except Exception as exc:  # diagnostic only - never break the request
        print(f"[mtplx] prefix-diverge diagnostic failed: {exc}", file=sys.stderr)


def _dense_mrope_state_of(vision_splice: Any | None):
    """The dense-path image position state a splice carries, or None.

    None for text requests (no import, no work), for every family but the
    dense Qwen3.5 / Qwen3.8 packs, and for requests that fell back to
    sequential positions.
    """
    if vision_splice is None or getattr(vision_splice, "dense_mrope", None) is None:
        return None
    from .dense_mrope import state_of

    return state_of(vision_splice)


_DRAFT_HEAD_WINDOWED_REASON = (
    "the draft head's history is windowed or on an explicit position mode, so "
    "its rows are not the prompt rows the image position table indexes"
)
_DRAFT_HEAD_MISALIGNED_RESTORE_REASON = (
    "the restored draft-head history is shorter than the restored prompt "
    "prefix (a history reset in an earlier turn), so its rows keep the stock "
    "positions they were stored with"
)
_DENSE_MROPE_DRAFT_REFUSED_REASON = (
    "this image request was kept off the compiled verify route (see "
    "vision_request_eager_verify), so its draft head keeps the stock route "
    "too: only an admitted request hands its compiled draft core the image "
    "delta"
)


def _dense_mrope_capable(rt: Any) -> bool:
    """Whether the served model carries the dense image position adapter."""

    from .dense_mrope import INSTALL_ATTR, DenseMRopeInstall

    install = getattr(getattr(rt, "model", None), INSTALL_ATTR, None)
    return isinstance(install, DenseMRopeInstall) and bool(install.installed)


def _dense_vision_compiled_verify_admission(
    vision_splice: Any | None, prompt_ids: Sequence[int], *, dense_model: bool = True
) -> dict[str, object]:
    """Can the compiled verify bank carry this dense-path request's positions?

    The dense sibling of ``_qwen4_vision_compiled_verify_admission``, with the
    same vocabulary: ``positions`` (``text`` | ``vision_sequential`` |
    ``vision_delta``), ``rope_delta`` (the request's delta, recorded whether
    or not it is admitted), ``images`` and ``refusal`` (a key of
    ``_VISION_COMPILED_VERIFY_REFUSALS``, or None). Host arithmetic only.

    Past the last image every position of the request's table is the
    sequence index plus one delta on all three axes, and a decode forward
    never writes a prompt row, so a bank whose containers rotate at
    ``offset + delta`` is the eager route bit for bit for every row it can
    write. The dense family has no pooled indexer keys, so the Flash-Next
    tail-block rule has no counterpart here. The draft head's first decode
    row is the LAST prompt row; a prompt ending on an image row would put a
    grid position there, but the prefill refuses that shape on every route
    (the final prompt token is forwarded without embeddings and may never be
    an image pad), so no rule is needed for it.

    The refusals that keep EVERY image request eager come before the
    sequential-positions answer, so a request whose table could not be
    built is kept eager by the same switches as one whose table was.
    """

    if vision_splice is None:
        return {"positions": "text", "rope_delta": None, "images": 0, "refusal": None}
    state = _dense_mrope_state_of(vision_splice)
    verdict: dict[str, object] = {
        "positions": "vision_delta" if state is not None else "vision_sequential",
        "rope_delta": None if state is None else int(state.delta),
        "images": _vision_image_count(vision_splice, prompt_ids),
        "refusal": None,
    }
    if not env_bool("MTPLX_QWEN4_VISION_COMPILED_VERIFY", default=True):
        # One kill switch for both families: the behaviour before the
        # compiled image routes, for every image request.
        verdict["refusal"] = "vision_kill_switch"
    elif _env_int("MTPLX_STATE_REBASE_EVERY", 0) > 0:
        verdict["refusal"] = "vision_state_rebase"
    elif dense_model and not env_bool("MTPLX_DENSE_VISION_COMPILED_VERIFY", default=True):
        # The dense route ships on, like Flash-Next's: every compiled image
        # round is bit-exact with the eager verifier from the same cache
        # (762 rounds, 09-21). Its free-running reply can differ from a
        # separately run eager arm through SDPA over padded buffers, the same
        # rounding class the compiled text lane has always carried. This is
        # the family-specific opt-out for that.
        verdict["refusal"] = "vision_dense_kill_switch"
    # No table (the request was prefilled at plain sequence positions and
    # decodes at them): the text trace, unless a switch above said no.
    return verdict


def _compiled_verify_width_for_depth(depth: int) -> int | None:
    """The compiled bank's widest verify for a request drafting up to ``depth``.

    None keeps the bank's own width (``MTPLX_COMPILED_VERIFY_MAX_LEN``, 6 by
    default), which serves every depth up to 5. A request drafting deeper
    (the 35B-A3B lane takes up to 6, ``profiles.QWEN36_35B_LANE_MAX_DEPTH``)
    verifies one row per draft plus the bonus row, so its bank is that wide
    and its deepest rounds are not sent to the eager verify by their width.
    """

    width = verify_max_width()
    return None if int(depth) + 1 <= width else int(depth) + 1


def _dense_draft_rope_delta(state: Any | None) -> int | None:
    """The delta a compiled draft core's promoted history cache owns.

    The request's delta while the draft head is row-aligned with the prompt:
    every row the core writes then sits past the last image row, at the
    sequence index plus the delta. None otherwise, because the eager draft
    route ropes a released draft head at its raw offset (a fresh, windowed
    or reset history holds no prompt rows).
    """

    if state is None or not state.mtp_aligned:
        return None
    return int(state.delta)


def _dense_mrope_release_draft_head(state: Any | None, reason: str | None) -> None:
    """Put the draft head of an armed request back on the stock rope.

    The adapter indexes the position table with the draft cache's own offset,
    which is the prompt index only while that cache holds one row per
    committed token from the start. ``reason`` None means the stock rope is
    exactly equivalent (every row left in the cache is past the prompt, where
    image positions are the sequence index plus one constant), so nothing is
    counted; otherwise the request is counted once.
    """
    if state is None or not state.mtp_aligned:
        return
    state.mtp_aligned = False
    if reason is not None:
        _note_demotion("vision_draft_head_sequential_positions", reason)


def _with_dense_mrope_request(fn):
    """Arm the dense-path image positions for a whole generation.

    Prefill, verify, repair, bonus, commit and copy rounds, and the draft
    head all rope through the same per-layer adapter, so one scope around the
    request covers every forward it runs. Text requests, and families whose
    splice carries no dense state, call straight through.
    """
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        state = _dense_mrope_state_of(kwargs.get("vision_splice"))
        if state is None:
            return fn(*args, **kwargs)
        from .dense_mrope import dense_mrope_scope

        with dense_mrope_scope(state):
            return fn(*args, **kwargs)

    return wrapper


def _vision_rope_scope_for(vision_splice: Any | None):
    """Context manager arming M-RoPE for forwards of a vision request.

    The (table, delta) pair rides the splice (derived per request from ids +
    grids by the serve layer); families that implement M-RoPE (qwen4_exp)
    read it via vision_rope_state() inside attention and self-slice by cache
    offset, so no per-forward plumbing is needed. Text requests and families
    without a table get a nullcontext — zero behavior change.

    The dense Qwen3.5 / Qwen3.8 path carries its own host-side state on the
    splice (mtplx.dense_mrope) and arms that instead; a splice holds one or
    the other, never both.
    """
    if vision_splice is None:
        # Text request: nothing to read, and the vision package stays
        # unimported.
        return contextlib.nullcontext()
    dense_mrope = _dense_mrope_state_of(vision_splice)
    if dense_mrope is not None:
        from .dense_mrope import dense_mrope_scope

        return dense_mrope_scope(dense_mrope)
    from mtplx.vision.splice import mrope_rope_state

    # The one predicate the session bank key is salted on as well, so a
    # request that ropes through this scope can never share a key with one
    # that does not.
    state = mrope_rope_state(vision_splice)
    if state is None:
        return contextlib.nullcontext()
    from .attention_context import vision_rope

    return vision_rope(*state)


def _decode_trunk_scope(vision_splice: Any | None):
    """The scope of ONE trunk (target model) forward inside the decode loop.

    Every trunk forward of the loop writes K rows and pooled indexer keys into
    the live cache, and the session bank stores that cache: the main verify, a
    copy round and its single-row repair, the repair forward, the lazy bonus
    commit and the final pending commit. For an image request all of them must
    rope at sequence index + M-RoPE delta, so the position scope travels with
    the verify attention phase instead of being opened by hand at one site.
    Builds 2.10.1 to 2.11.3 opened it around the main verify only; the other
    forwards roped at the raw cache index, |delta| positions away from every
    other row of the conversation (about 990 with one 1,024-token image).

    Draft-head forwards and history appends never enter this scope: they run
    through rt.draft_mtp and _append_mtp_history, outside the verify phase,
    and keep the rope they had. They cannot break exactness (the verify
    decides every token); their positions are a separate, measured change.

    A text request gets the very context manager this loop entered before,
    the verify phase, so nothing about its forwards changes.
    """

    if vision_splice is None:
        return attention_phase("decode_verify")
    return _decode_trunk_scope_with_positions(vision_splice)


@contextmanager
def _decode_trunk_scope_with_positions(vision_splice: Any):
    with attention_phase("decode_verify"), _vision_rope_scope_for(vision_splice):
        yield


def _with_vision_rope(fn):
    """Open the M-RoPE scope around a prompt-state builder.

    Applied to restore_or_prefill_prompt_state so every prefill forward —
    request lane, warm-restore re-forward, and the idle postcommit history
    store — ropes vision spans identically. Wrong rope on any one of these
    would poison banked states for later exact restores.
    """
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _vision_rope_scope_for(kwargs.get("vision_splice")):
            return fn(*args, **kwargs)

    return wrapper


def _with_prefill_context_tokens(fn):
    """Bind context-local ``_CURRENT_PREFILL_CONTEXT_TOKENS`` from ``prompt_ids`` (zero os.environ writes)."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        pids = kwargs.get("prompt_ids")
        if pids is None and len(args) >= 2:
            pids = args[1]
        if pids is not None:
            with _prefill_context_tokens_scope(len(pids)):
                return fn(*args, **kwargs)
        return fn(*args, **kwargs)

    return wrapper


@_with_prefill_context_tokens
@_with_ple_first_gather_early
@_with_vision_rope
def restore_or_prefill_prompt_state(
    rt: MTPLXRuntime,
    prompt_ids: list[int],
    *,
    base_hidden_variant: str | None = None,
    mtp_hidden_variant: str | None = None,
    mtp_history_policy: str = "cycle",
    session_bank: Any | None = None,
    restore_mode: str = "clone",
    session_id: str | None = None,
    template_hash: str | None = None,
    draft_head_identity: str | None = None,
    policy_fingerprint: str | None = None,
    abort_check: Callable[[], bool] | None = None,
    prefill_callback: Callable[[dict[str, Any]], None] | None = None,
    vision_splice: Any | None = None,
    store_prefix_snapshot: bool | None = None,
    stable_prefix_len: int | None = None,
    capture_hidden: bool | None = None,
) -> PromptState:
    """Build the initial prompt state used by MTP-k decode.

    capture_hidden: None follows the runtime gate (MTP runtimes capture the
    final-row hidden for the draft head); False skips it — the AR lane's
    contract, where hidden is a env-gated diagnostic only.

    This is the first mechanical split point for the serving engine. It keeps
    today's cold path behavior intact while giving EngineSession a concrete
    target for future warm SessionBank restores.

    store_prefix_snapshot: store the completed prompt-boundary state into the
    session bank before decode starts (None = follow the
    MTPLX_SESSION_STORE_ON_PREFILL env gate). This makes warm turns
    cadence-independent for agent loops: the idle async postcommit aborts
    whenever foreground work is pending and never retries, so back-to-back
    tool-calling turns otherwise starve the cache and full-prefill every
    turn (2026-07-02 diagnosis). The KV for the prompt is already computed
    here — the only cost is the bank's snapshot copy, taken only when the
    new-prefill suffix is large enough to have been a real miss.
    """
    _clear_restore_resize_failure()
    # The state's report names this call's read alone: a prompt served whole
    # from the cache reads nothing and must not show the read before it.
    _PREFILL_CHUNK_RECORDS.clear()
    bank_key_ids: list[int] | None = None
    vision_restore_spans: list[tuple[int, int]] | None = None
    if vision_splice is not None and session_bank is not None:
        # Image content is not represented in token ids, so raw prefix reuse
        # would alias different images. The bank may only participate through
        # the content-keyed view: image pad positions remapped to surrogates
        # derived from each image's byte digest, making the key sequence a
        # pure function of text + pixels. Without that identity the server
        # bypasses the bank; enforce the invariant here as well.
        from mtplx.vision.splice import vision_bank_key_ids, vision_image_spans

        bank_key_ids = vision_bank_key_ids(prompt_ids, vision_splice)
        if bank_key_ids is None:
            raise ValueError(
                "vision requests must not use the session bank without "
                "content-keyed ids"
            )
        # Restore-safety spans: a prefix match may not END inside an image's
        # pad run — id-equality there is not input-equality (embeddings ride
        # out-of-band), so a partial-span restore resurrects another image's
        # KV. Full-span matches (same pixels -> same surrogates through the
        # span) stay fully warm. 2026-08-07 pillar alias-leg regression.
        vision_restore_spans = vision_image_spans(bank_key_ids, vision_splice)
    # An image prompt keeps recurrent checkpoints anywhere but inside its
    # images: a restore resumes at a whole image's edge, never in its rows
    # (vision.splice.inside_image). Without known spans nothing says where
    # the images are, so such a prompt keeps none.
    checkpoint_image_spans: tuple[tuple[int, int], ...] = tuple(
        (int(start), int(end)) for start, end in (vision_restore_spans or ())
    )
    first_image_start: int | None = (
        checkpoint_image_spans[0][0] if checkpoint_image_spans else None
    )
    keep_checkpoints = (
        session_bank is not None
        and _gdn_boundary_capture_enabled()
        and (vision_splice is None or first_image_start is not None)
    )
    base_hidden_variant = _resolve_runtime_base_hidden_variant(rt, base_hidden_variant)
    mtp_hidden_variant = _resolve_runtime_mtp_hidden_variant(rt, mtp_hidden_variant)
    mtp_position_mode = _resolve_runtime_mtp_position_mode(rt)
    # Normalized once: the bank's per-entry compares are shared across its
    # lookups when they are handed the same tuple object.
    prompt_tuple = as_token_tuple(prompt_ids)
    mtp_history_policy = _resolve_mtp_history_policy(
        mtp_history_policy,
        len(prompt_ids),
    )
    if not rt.mtp_enabled and _mtp_history_uses_committed_cache(mtp_history_policy):
        # Target-only AR runtimes (e.g. laguna_ar) carry no MTP head, so a
        # committed/last_window history policy would enter the
        # _prefill_committed_mtp_history_streaming branch and call
        # rt.make_mtp_cache(), which raises "MTP is not enabled for this
        # runtime". Degrade to the cycle (AR) prefill path, which banks only
        # the trunk cache — the prefix-reuse benefit AR turns actually use.
        # MTP-enabled runtimes keep their requested committed policy.
        mtp_history_policy = "cycle"
    mtp_history_window_tokens = (
        _mtp_history_last_window_tokens() if mtp_history_policy == "last_window" else 0
    )
    _dense_mrope = _dense_mrope_state_of(vision_splice)
    if _dense_mrope is not None:
        # The table was built for the ids the splice was built for; refuse a
        # prompt whose image tokens moved since (a suffix appended after the
        # last image is fine, those rows rope at index + delta).
        _dense_mrope.check_prompt(prompt_ids, int(vision_splice.image_pad_token_id))
        if mtp_history_policy == "cycle":
            # Per-cycle draft caches hold rows past the prompt only, where
            # the stock rope is exactly the image-request rope.
            _dense_mrope_release_draft_head(_dense_mrope, None)
        elif mtp_history_policy != "committed" or mtp_position_mode != "cache":
            _dense_mrope_release_draft_head(_dense_mrope, _DRAFT_HEAD_WINDOWED_REASON)
    # Dashboard prefill instrumentation. We fire `phase: "started"` before
    # any restore/prefill work runs (so the UI can flip into prefill mode
    # immediately), `phase: "chunk"` from inside the chunked path after
    # each chunk completes, and `phase: "completed"` just before this
    # function returns. The callback must be cheap and exception-safe —
    # it runs on the generation hot path.
    prefill_started_s = time.perf_counter()

    def _reread(restore_point: int, source: str) -> dict[str, Any]:
        # Why part of the prompt is read again, published before the replay
        # (mtplx/prefill_plan.py): bank accessors only, no tensor work.
        from mtplx.prefill_plan import reread_facts

        return reread_facts(
            session_bank=session_bank,
            session_id=session_id,
            bank_ids=bank_key_ids if bank_key_ids is not None else prompt_ids,
            restore_point=restore_point,
            source=source,
            image_spans=vision_restore_spans,
        )

    if prefill_callback is not None:
        try:
            prefill_callback(
                {
                    "phase": "started",
                    "tokens_done": 0,
                    "tokens_total": int(len(prompt_ids)),
                    "cached_tokens": 0,
                    "new_prefill_tokens": int(len(prompt_ids)),
                    "elapsed_s": 0.0,
                    "started_s": prefill_started_s,
                }
            )
        except Exception:
            pass

    def _maybe_store_prefix_snapshot(state: PromptState) -> None:
        enabled = (
            _store_on_prefill_env_enabled()
            if store_prefix_snapshot is None
            else bool(store_prefix_snapshot)
        )
        if not enabled or session_bank is None:
            if session_bank is None:
                skip_reason = "no_bank"
            elif store_prefix_snapshot is None:
                # The operator's kill switch.
                skip_reason = "disabled"
            else:
                # This request's caller decided (the memory admission, or a
                # postcommit whose snapshot could never be banked).
                skip_reason = "skipped_for_request"
            state.prefill_store_snapshot = {
                "stored": False,
                "skip_reason": skip_reason,
            }
            return
        if vision_splice is not None and bank_key_ids is None:
            state.prefill_store_snapshot = {
                "stored": False,
                "skip_reason": "vision_no_bank_key",
            }
            return
        if int(state.suffix_tokens or 0) < _store_on_prefill_min_suffix():
            # Warm restore or trivial extension: the existing postcommit
            # machinery owns those; storing again would just churn the bank.
            state.prefill_store_snapshot = {
                "stored": False,
                "skip_reason": "min_suffix",
                "suffix_tokens": int(state.suffix_tokens or 0),
            }
            return
        if os.environ.get("MTPLX_DEBUG_PREFIX_DIVERGENCE"):
            print(
                f"[mtplx] store-on-prefill: len={len(prompt_ids)} "
                f"boundaries={len(list(getattr(state, 'gdn_boundaries', None) or []))} "
                f"cached={int(state.cached_tokens)} restore={state.restore_mode}",
                file=sys.stderr,
                flush=True,
            )
        store_started = time.perf_counter()
        snapshot_done = store_started
        try:
            boundaries = list(getattr(state, "gdn_boundaries", None) or [])
            if one_copy_store(rt):
                # One-copy store: a lease plus a prompt-end anchor, never a
                # snapshot of views the decode would then have to copy.
                bank_fields = prompt_lease_fields(
                    state.trunk_cache,
                    committed_mtp_cache=state.committed_mtp_cache,
                    hidden=state.hidden,
                    prompt_len=len(prompt_ids),
                    boundaries=boundaries,
                    runtime=rt,
                    resumed_at=int(state.cached_tokens),
                    lease_point=state.lease_point,
                )
                has_mtp = state.committed_mtp_cache is not None
            else:
                mtp_snapshot = (
                    snapshot_cache(state.committed_mtp_cache)
                    if state.committed_mtp_cache is not None
                    else None
                )
                bank_fields = {
                    "keep_live_ref": False,
                    "mtp_history_snapshot": mtp_snapshot,
                    "gdn_boundaries": boundaries,
                }
                has_mtp = mtp_snapshot is not None
            snapshot_done = time.perf_counter()
            put_timing: dict[str, object] = {}
            entry = session_bank.put(
                runtime=rt,
                token_ids=list(bank_key_ids if bank_key_ids is not None else prompt_ids),
                cache=state.trunk_cache,
                logits=state.logits,
                hidden=state.hidden,
                hidden_variant=base_hidden_variant,
                session_id=session_id,
                template_hash=template_hash,
                mtp_history_policy=mtp_history_policy,
                draft_head_identity=draft_head_identity,
                policy_fingerprint=policy_fingerprint,
                snapshot_epoch=len(prompt_ids),
                mtp_snapshot_epoch=len(prompt_ids) if has_mtp else None,
                timing_out=put_timing,
                **bank_fields,
            )
            put_done = time.perf_counter()
            state.prefill_store_snapshot = _prefill_store_result(
                entry,
                suffix_tokens=int(state.suffix_tokens),
                elapsed_s=put_done - store_started,
                mtp_snapshot_elapsed_s=snapshot_done - store_started,
                put_elapsed_s=put_done - snapshot_done,
                put_timing=put_timing,
            )
        except Exception as exc:
            # Cache priming must never break or slow the request path in a
            # user-visible way; a failed store just means a cold next turn.
            state.prefill_store_snapshot = {
                "stored": False,
                "reason": f"prefill_store_error:{type(exc).__name__}",
                "suffix_tokens": int(state.suffix_tokens),
                "elapsed_s": time.perf_counter() - store_started,
                "mtp_snapshot_elapsed_s": max(0.0, snapshot_done - store_started),
            }

    def _emit_prefill_complete(state: PromptState) -> PromptState:
        # What a prompt anchor of this cache holds, for the next admission's
        # bill (one_copy.note_anchor); a read of shapes, once per process.
        one_copy_note_anchor(rt, state.trunk_cache)
        state.prefill_forwards = _prefill_forwards()
        if session_bank is not None:
            sink_cuts_forwards = (
                _sink_cuts_forwards(state.gdn_boundaries)
                if isinstance(state.gdn_boundaries, CheckpointSink)
                else (vision_splice is None)
            )
            state.gdn_boundaries = _ensure_post_image_prompt_end_boundary(
                state.gdn_boundaries,
                runtime=rt,
                trunk_cache=state.trunk_cache,
                hidden=state.hidden,
                prompt_len=len(prompt_ids),
                image_spans=checkpoint_image_spans,
                session_bank=session_bank,
                cuts_forwards=sink_cuts_forwards,
                keep_checkpoints=keep_checkpoints,
                restore_point=int(state.cached_tokens) if state.cached_tokens else None,
                stable_prefix_len=stable_prefix_len,
                system_end=_system_prompt_end(rt, prompt_ids),
                turn_start=_user_turn_start(rt, prompt_ids),
            )
            state.checkpoint_coverage = checkpoint_coverage(
                state.gdn_boundaries,
                budget_bytes=getattr(session_bank, "checkpoint_budget_bytes", None),
                first_image_start=first_image_start,
            )
        _maybe_store_prefix_snapshot(state)
        if prefill_callback is None:
            return state
        try:
            elapsed = max(0.0, time.perf_counter() - prefill_started_s)
            new_tokens = int(state.suffix_tokens)
            wall_tok_s = (
                (new_tokens / elapsed) if elapsed > 0 and new_tokens > 0 else None
            )
            compute_elapsed = max(0.0, float(state.prompt_eval_time_s or 0.0))
            compute_tok_s = (
                (new_tokens / compute_elapsed)
                if compute_elapsed > 0 and new_tokens > 0
                else None
            )
            prefill_callback(
                {
                    "phase": "completed",
                    "tokens_total": int(len(prompt_ids)),
                    "cached_tokens": int(state.cached_tokens),
                    "new_prefill_tokens": new_tokens,
                    "elapsed_s": elapsed,
                    "prompt_eval_time_s": compute_elapsed,
                    "prefill_tok_s": compute_tok_s if compute_tok_s is not None else wall_tok_s,
                    "prefill_compute_tok_s": compute_tok_s,
                    "prefill_wall_tok_s": wall_tok_s,
                    "cache_hit": bool(state.cache_hit),
                    # The cache outcome as the request's stats will report
                    # it, so a request cancelled during decode can still say
                    # where its prompt came from.
                    "cache_source": state.cache_source,
                    "cache_miss_reason": state.cache_miss_reason,
                    "ssd_cache_hit": bool(state.ssd_cache_hit),
                    "ssd_cached_tokens": int(state.ssd_cached_tokens),
                    "ssd_restore_s": float(state.ssd_restore_s),
                    "ssd_suffix_tokens": new_tokens if state.ssd_cache_hit else 0,
                    "session_restore_served": dict(
                        getattr(state, "restore_served", None) or {}
                    ),
                }
            )
        except Exception:
            pass
        return state

    _check_postcommit_abort(abort_check)
    if session_bank is not None and _env_truthy("MTPLX_DEBUG_PREFIX_DIVERGENCE"):
        _debug_prefix_divergence(rt, prompt_ids, session_bank)
    if session_bank is not None:
        restore_cache_factory = _session_restore_cache_factory(rt)
        normalized_restore_mode = str(restore_mode).replace("-", "_")
        allow_live_frontier_reference = (
            normalized_restore_mode in {"reference", "reference_lease"}
            and _session_live_frontier_reference_restore_enabled()
        )
        effective_restore_mode = (
            "clone"
            if restore_cache_factory is not None
            and normalized_restore_mode in {"reference", "reference_lease"}
            and not allow_live_frontier_reference
            else restore_mode
        )
        # The bank only ever sees the content-keyed view of a vision prompt;
        # for text prompts the two views are the same list.
        bank_match_ids = (
            as_token_tuple(bank_key_ids) if bank_key_ids is not None else prompt_tuple
        )
        exact_prefix_len = 0
        try:
            longest_prefix = getattr(session_bank, "longest_prefix", None)
            if callable(longest_prefix):
                exact_entry = longest_prefix(bank_match_ids)
                if exact_entry is not None:
                    exact_prefix_len = int(
                        getattr(exact_entry, "prefix_len", 0) or 0
                    )
        except Exception:
            exact_prefix_len = 0
        # With no exact prefix in RAM, an SSD entry that is a whole prefix of
        # the prompt (a session the bank spilled) is the exact lane's to
        # serve: session_bank.restore() reads it back (ssd_clone). The near
        # lane cannot serve it (it needs matched < prefix_len), so it is the
        # floor that lane must beat. Without it the near lane hydrated the
        # spilled entry, refused it, and served a RAM neighbour that shares
        # only the system prompt: 2026-10-09, a 58,529-token turn restored
        # 4,019 tokens and re-read the rest (143 s) while its own 57,989
        # tokens sat on disk, and held the hydrated copy (5.4 GB) through
        # that prefill. A candidate in RAM that reaches the same point is
        # served ahead of the SSD read (``floor_on_ssd``).
        near_restore_floor = exact_prefix_len
        if exact_prefix_len == 0:
            try:
                cold_exact_prefix_len = getattr(
                    session_bank, "cold_exact_prefix_len", None
                )
                if callable(cold_exact_prefix_len):
                    near_restore_floor = int(
                        cold_exact_prefix_len(
                            bank_match_ids,
                            model_path=str(rt.model_path),
                            mtp_enabled=bool(rt.mtp_enabled),
                            hidden_variant=base_hidden_variant,
                            template_hash=template_hash,
                            mtp_history_policy=mtp_history_policy,
                            draft_head_identity=draft_head_identity,
                            policy_fingerprint=policy_fingerprint,
                        )
                        or 0
                    )
            except Exception:
                near_restore_floor = 0

        tried_larger_near_prefix = False
        # Image prompts take the near/block-prefix lanes in their content-keyed
        # view (bank_key_ids, passed as match_ids; the model still reads the
        # real ids): a divergent screenshot turn resumes at the newest
        # checkpoint under the divergence instead of re-reading the whole
        # conversation (2026-09-29: 123K-138K tokens cold on every such turn).
        # Fires on RAM exact-miss too (exact_prefix_len == 0): supersede
        # removes short same-lineage RAM entries as turns extend, so a
        # divergent agent turn often has rich near-prefix candidates in RAM
        # but NO RAM exact match — gating this lane on an exact hit sent
        # those turns to session_bank.restore(), whose SSD fallback served a
        # stale short clean-prefix entry instead (#121, turns 6+ in the
        # 2026-07-16 replay: ssd_clone at 2361 while RAM candidates matched
        # 2770+ with boundaries).
        if exact_prefix_len < len(prompt_ids):
            # A short exact-prefix entry must not shadow a longer entry that
            # shares a bigger prompt prefix. Pre-v2 the block-prefix lane was
            # OpenCode-compact-only because broad block reuse could restore KV
            # to `matched` while recurrent state stayed at the stored end,
            # visibly degrading answers. kvcache-v2's boundary-true restore
            # closed that class fail-safe (hybrid entries without a stored
            # recurrent boundary at/below the match point are skipped), so the
            # lane is safe for every client. Without it, agent harnesses whose
            # transcripts diverge >8 tokens before the stored end (Pi,
            # little-coder, Hermes, ...) froze on the oldest exact prefix and
            # re-prefilled a growing suffix every turn (issue #138).
            #   - OpenCode-compact keeps its unconditional True (unchanged).
            #   - Other clients: env-decided default (block restore on, the
            #     MTPLX_SESSION_BLOCK_PREFIX_RESTORE=0 kill-switch honored)
            #     while boundary-true restore is enabled; tiny-gap-only when
            #     the boundary-true off-switch restores pre-v2 semantics.
            if _opencode_compact_tool_history_policy(policy_fingerprint):
                allow_block_prefix: bool | None = True
            elif _boundary_true_restore_enabled():
                allow_block_prefix = None
            else:
                allow_block_prefix = False
            tried_larger_near_prefix = True
            near_prompt_state = _restore_near_prefix_prompt_state(
                rt,
                prompt_tuple,
                base_hidden_variant=base_hidden_variant,
                mtp_hidden_variant=mtp_hidden_variant,
                mtp_history_policy=mtp_history_policy,
                session_bank=session_bank,
                template_hash=template_hash,
                draft_head_identity=draft_head_identity,
                policy_fingerprint=policy_fingerprint,
                min_restore_tokens=near_restore_floor,
                floor_on_ssd=exact_prefix_len == 0 and near_restore_floor > 0,
                allow_block_prefix=allow_block_prefix,
                abort_check=abort_check,
                chunk_callback=prefill_callback,
                chunk_started_s=prefill_started_s,
                match_ids=bank_key_ids,
                checkpoint_image_spans=checkpoint_image_spans,
                vision_splice=vision_splice,
                session_id=session_id,
                cache_factory=restore_cache_factory,
                # Tool-round prefix stability (defect A): the suffix prefill
                # behind this lane must treat the pre-nudge stable edge as a
                # mandatory chunk boundary so a recurrent snapshot exists
                # exactly where the next request's history diverges from the
                # committed stream. Lane 2 below has always forwarded this;
                # omitting it here left the hottest tool-round path
                # block-rounding down ~one 256-token block per round.
                stable_prefix_len=stable_prefix_len,
                reread=_reread,
            )
            if near_prompt_state is not None:
                return _emit_prefill_complete(near_prompt_state)

        restore_started = time.perf_counter()
        restored = session_bank.restore(
            rt,
            bank_match_ids,
            mode=effective_restore_mode,
            session_id=session_id,
            hidden_variant=base_hidden_variant,
            template_hash=template_hash,
            mtp_history_policy=mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=policy_fingerprint,
            cache_factory=restore_cache_factory,
        )
        restore_elapsed_s = time.perf_counter() - restore_started
        if (
            restored is not None
            and restored.mtp_history_cache is None
            and _mtp_history_uses_committed_cache(mtp_history_policy)
        ):
            # The entry matched but holds no draft history to resume from, so
            # this turn prefills cold: report that, not the server's default
            # new_session (2.12.2 hid #591 behind that label).
            session_bank.last_miss_reason = "no_snapshot_coverage"
            if isinstance(getattr(session_bank, "last_prefix_diagnostic", None), dict):
                session_bank.last_prefix_diagnostic["miss_reason"] = (
                    "missing_committed_mtp_history"
                )
        if restored is not None and (
            not _mtp_history_uses_committed_cache(mtp_history_policy)
            or restored.mtp_history_cache is not None
        ):
            suffix = list(prompt_ids[restored.entry.prefix_len :])
            inherited_boundaries = _inherited_gdn_boundaries(
                restored.entry,
                restored.entry.prefix_len,
                budget_bytes=getattr(session_bank, "checkpoint_budget_bytes", None),
            )
            # A one-copy lease taken for a suffix prefill goes back to the
            # bank at its restore point if the prefill stops early.
            lease_back = (
                one_copy_lease_return(
                    session_bank,
                    rt,
                    restore_mode=restored.restore_mode,
                    cache=restored.cache,
                    mtp_history_cache=restored.mtp_history_cache,
                    token_ids=getattr(restored.entry, "token_ids", None),
                    hidden=restored.hidden,
                    source=restored.entry,
                    boundaries=inherited_boundaries,
                )
                if suffix
                else None
            )
            try:
                _check_postcommit_abort(abort_check)
            except BaseException:
                if lease_back is not None:
                    lease_back.give_back()
                raise
            exact_served: dict[str, Any] = {
                "entry_prefix_len": int(restored.entry.prefix_len),
                "entry_token_hash": str(
                    getattr(restored.entry, "token_hash", "") or ""
                ),
                "requested_matched": int(restored.entry.prefix_len),
                "actual_restore_point": int(restored.entry.prefix_len),
                "boundary_restore": False,
                "storage_restore_mode": str(restored.restore_mode),
                "lazy_kv": bool(getattr(restored.entry, "lazy_kv", False)),
                "candidate_index": 0,
            }
            _done_at = getattr(restored.entry, "cold_encode_completed_at", None)
            exact_served["encode_completed"] = _done_at is not None
            if _done_at is not None:
                exact_served["encode_completed_age_s"] = round(
                    max(0.0, time.monotonic() - float(_done_at)), 3
                )
            if os.environ.get("MTPLX_DEBUG_PREFIX_DIVERGENCE"):
                print(
                    f"[mtplx] exact-restore: entry_len={restored.entry.prefix_len} "
                    f"entry_boundaries={len(list(getattr(restored.entry, 'gdn_boundaries', None) or []))} "
                    f"inherited={len(inherited_boundaries)} suffix={len(suffix)}",
                    file=sys.stderr,
                    flush=True,
                )
            if not suffix:
                repage_time = _maybe_repage_target_prefill_cache(
                    rt, restored.cache
                )
                return _emit_prefill_complete(PromptState(
                    trunk_cache=restored.cache,
                    logits=restored.logits,
                    hidden=restored.hidden,
                    committed_mtp_cache=restored.mtp_history_cache,
                    token_prefix=prompt_tuple,
                    prompt_eval_time_s=repage_time,
                    cache_restore_time_s=restore_elapsed_s,
                    mtp_history_policy=mtp_history_policy,
                    mtp_history_window_tokens=mtp_history_window_tokens,
                    cached_tokens=restored.entry.prefix_len,
                    suffix_tokens=0,
                    cache_hit=True,
                    cache_source=getattr(restored, "cache_source", "ram"),
                    ssd_cache_hit=bool(getattr(restored, "ssd_cache_hit", False)),
                    ssd_cached_tokens=int(getattr(restored, "ssd_cached_tokens", 0) or 0),
                    ssd_restore_s=float(getattr(restored, "ssd_restore_s", 0.0) or 0.0),
                    restore_mode=restored.restore_mode,
                    gdn_boundaries=inherited_boundaries,
                    restore_served=exact_served,
                ))

            try:
                _check_postcommit_abort(abort_check)
                _emit_prefill_restore_progress(
                    prefill_callback,
                    tokens_total=len(prompt_ids),
                    cached_tokens=restored.entry.prefix_len,
                    new_prefill_tokens=len(suffix),
                    started_s=prefill_started_s,
                    cache_source=getattr(restored, "cache_source", "ram"),
                    ssd_cache_hit=bool(getattr(restored, "ssd_cache_hit", False)),
                    ssd_cached_tokens=int(
                        getattr(restored, "ssd_cached_tokens", 0) or 0
                    ),
                    ssd_restore_s=float(getattr(restored, "ssd_restore_s", 0.0) or 0.0),
                    ssd_suffix_tokens=len(suffix),
                    reread=(
                        _reread(
                            int(restored.entry.prefix_len),
                            str(getattr(restored, "cache_source", "ram") or "ram"),
                        )
                        if prefill_callback is not None
                        else None
                    ),
                )
                # An image prompt's sink records only where the plain chunk
                # grid already ends a forward, and nothing inside an image:
                # its suffix prefill stays exactly what it was when it kept
                # none.
                suffix_boundary_sink: list[tuple[int, Any, Any]] | None = (
                    _checkpoint_sink(
                        inherited_boundaries,
                        session_bank=session_bank,
                        prompt_len=len(prompt_ids),
                        restore_point=restored.entry.prefix_len,
                        stable_prefix_len=stable_prefix_len,
                        image_spans=checkpoint_image_spans,
                        cuts_forwards=vision_splice is None,
                        system_end=_system_prompt_end(rt, prompt_ids),
                        turn_start=_user_turn_start(rt, prompt_ids),
                    )
                    if keep_checkpoints
                    else None
                )
                if vision_splice is not None:
                    # Rows for pads inside the restored prefix are already
                    # baked into the restored KV; the suffix consumes strictly
                    # after them.
                    pad_id = int(vision_splice.image_pad_token_id)
                    vision_splice.cursor = sum(
                        1
                        for token in prompt_ids[: restored.entry.prefix_len]
                        if token == pad_id
                    )
                suffix_logits, suffix_hidden, suffix_time, mtp_history_time = (
                    _prefill_restored_prompt_suffix(
                        rt,
                        restored,
                        suffix,
                        base_hidden_variant=base_hidden_variant,
                        mtp_hidden_variant=mtp_hidden_variant,
                        mtp_history_policy=mtp_history_policy,
                        abort_check=abort_check,
                        chunk_callback=prefill_callback,
                        tokens_total=len(prompt_ids),
                        cached_tokens=restored.entry.prefix_len,
                        chunk_started_s=prefill_started_s,
                        gdn_boundary_sink=suffix_boundary_sink,
                        vision_splice=vision_splice,
                        stable_prefix_len=stable_prefix_len,
                        # The whole prompt: see the near-prefix caller above.
                        plan_ids=prompt_ids,
                    )
                )
            except BaseException:
                if lease_back is not None:
                    lease_back.give_back()
                raise
            return _emit_prefill_complete(PromptState(
                trunk_cache=restored.cache,
                logits=suffix_logits,
                hidden=suffix_hidden,
                committed_mtp_cache=restored.mtp_history_cache,
                token_prefix=prompt_tuple,
                prompt_eval_time_s=suffix_time + mtp_history_time,
                prompt_mtp_history_time_s=mtp_history_time,
                cache_restore_time_s=restore_elapsed_s,
                mtp_history_policy=mtp_history_policy,
                mtp_history_window_tokens=mtp_history_window_tokens,
                cached_tokens=restored.entry.prefix_len,
                suffix_tokens=len(suffix),
                cache_hit=True,
                cache_source=getattr(restored, "cache_source", "ram"),
                ssd_cache_hit=bool(getattr(restored, "ssd_cache_hit", False)),
                ssd_cached_tokens=int(getattr(restored, "ssd_cached_tokens", 0) or 0),
                ssd_restore_s=float(getattr(restored, "ssd_restore_s", 0.0) or 0.0),
                restore_mode=restored.restore_mode,
                gdn_boundaries=(
                    suffix_boundary_sink
                    if suffix_boundary_sink is not None
                    else inherited_boundaries
                ),
                restore_served=exact_served,
                lease_point=lease_back.anchor if lease_back is not None else None,
            ))

        near_prompt_state = _restore_near_prefix_prompt_state(
            rt,
            prompt_ids,
            base_hidden_variant=base_hidden_variant,
            mtp_hidden_variant=mtp_hidden_variant,
            mtp_history_policy=mtp_history_policy,
            session_bank=session_bank,
            template_hash=template_hash,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=policy_fingerprint,
            min_restore_tokens=0 if tried_larger_near_prefix else exact_prefix_len,
            abort_check=abort_check,
            chunk_callback=prefill_callback,
            chunk_started_s=prefill_started_s,
            cache_factory=restore_cache_factory,
            stable_prefix_len=stable_prefix_len,
            match_ids=bank_key_ids,
            checkpoint_image_spans=checkpoint_image_spans,
            vision_splice=vision_splice,
            session_id=session_id,
            reread=_reread,
        )
        if near_prompt_state is not None:
            return _emit_prefill_complete(near_prompt_state)

    if prefill_callback is not None:
        # Nothing restorable: say why before the full read starts.
        _emit_prefill_restore_progress(
            prefill_callback,
            tokens_total=len(prompt_ids),
            cached_tokens=0,
            new_prefill_tokens=len(prompt_ids),
            started_s=prefill_started_s,
            reread=_reread(0, "none"),
        )
    mtp_history_cache = None
    prompt_history_time = 0.0
    mtp_history_position_base = 1 if mtp_position_mode == "absolute" else 0
    # kvcache-v2: capture interior recurrent boundaries during the cold prefill
    # whenever the result will be banked — they are what make sub-prefix
    # restores on hybrid models exact instead of approximate. An image
    # prompt keeps the ones outside its images (a later turn that changes
    # something after an image resumes under the change, past the images it
    # shares), recorded only where the plain chunk grid ends a forward so
    # its prefill is unchanged; it kept none until 2026-09-30, so every
    # screenshot turn that missed the cache re-read the whole conversation.
    gdn_boundary_sink: list[tuple[int, Any]] | None = (
        _checkpoint_sink(
            [],
            session_bank=session_bank,
            prompt_len=len(prompt_ids),
            stable_prefix_len=stable_prefix_len,
            image_spans=checkpoint_image_spans,
            cuts_forwards=vision_splice is None,
            system_end=_system_prompt_end(rt, prompt_ids),
            turn_start=_user_turn_start(rt, prompt_ids),
        )
        if keep_checkpoints
        else None
    )
    if _mtp_history_uses_committed_cache(mtp_history_policy):
        if _sustained_prefill_enabled():
            (
                cache,
                logits,
                hidden,
                mtp_history_cache,
                target_time,
                prompt_history_time,
                mtp_history_position_base,
            ) = _prefill_committed_mtp_history_streaming(
                rt,
                prompt_ids,
                base_hidden_variant=base_hidden_variant,
                mtp_hidden_variant=mtp_hidden_variant,
                mtp_position_mode=mtp_position_mode,
                history_window_tokens=(
                    mtp_history_window_tokens
                    if mtp_history_policy == "last_window"
                    else None
                ),
                abort_check=abort_check,
                chunk_callback=prefill_callback,
                cached_tokens=0,
                chunk_started_s=prefill_started_s,
                vision_splice=vision_splice,
                stable_prefix_len=stable_prefix_len,
                gdn_boundary_sink=gdn_boundary_sink,
            )
            prompt_eval_time = target_time + prompt_history_time
        else:
            _assert_safe_long_context_prefill(len(prompt_ids))
            _check_postcommit_abort(abort_check)
            cache, logits, hidden, prompt_hidden, target_time = (
                _prefill_with_hidden_sequence(
                    rt,
                    prompt_ids,
                    hidden_variant=base_hidden_variant,
                    vision_splice=vision_splice,
                )
            )
            _check_postcommit_abort(abort_check)
            prompt_eval_time = target_time
            mtp_history_cache = rt.make_mtp_cache()
            if len(prompt_ids) > 1:
                history_token_ids = prompt_ids[1:]
                history_hidden = prompt_hidden[:, :-1, :]
                history_window_start = 1
                if mtp_history_policy == "last_window":
                    keep = min(len(history_token_ids), mtp_history_window_tokens)
                    dropped = len(history_token_ids) - keep
                    mtp_history_position_base = (
                        dropped + 1 if mtp_position_mode == "absolute" else max(0, dropped)
                    )
                    history_token_ids = history_token_ids[-keep:]
                    history_hidden = history_hidden[:, -keep:, :]
                    history_window_start = 1 + dropped
                history_embeddings = None
                if vision_splice is not None:
                    pad_id = vision_splice.image_pad_token_id
                    rows_before = sum(
                        1 for token in prompt_ids[:history_window_start] if token == pad_id
                    )
                    if any(token == pad_id for token in history_token_ids):
                        from mtplx.vision.splice import spliced_embeddings_for_window

                        history_embeddings = spliced_embeddings_for_window(
                            rt.embed_tokens,
                            mx.array([history_token_ids]),
                            vision_splice,
                            rows_before=rows_before,
                        )
                prompt_history_time = _append_mtp_history(
                    rt,
                    mtp_history_cache,
                    history_hidden,
                    history_token_ids,
                    phase="prefill",
                    mtp_hidden_variant=mtp_hidden_variant,
                    position_offset=(
                        mtp_history_position_base
                        if mtp_position_mode == "absolute" or mtp_history_policy == "last_window"
                        else None
                    ),
                    input_embeddings=history_embeddings,
                )
                prompt_eval_time += prompt_history_time
    else:
        # Only request hidden states from a runtime that can produce them.
        # Target-only AR runtimes (laguna_ar) have no draft head: their
        # forward_ar returns logits alone, so _prefill(return_hidden=True)
        # would unpack a lone logits array as (logits, hidden) and raise
        # "not enough values to unpack (expected 2, got 1)" (the cycle-policy
        # AR snapshot path exposed this once the committed-branch crash was
        # fixed). MTP runtimes still get hidden — the draft head needs it —
        # and this mirrors generate_ar, which gates return_hidden on
        # rt.mtp_enabled. hidden stays None for AR; nothing downstream in the
        # AR path consumes it (the bank stores trunk cache only).
        cache, logits, hidden, target_time = _prefill(
            rt,
            prompt_ids,
            return_hidden=(
                rt.mtp_enabled if capture_hidden is None else bool(capture_hidden)
            ),
            hidden_variant=base_hidden_variant,
            abort_check=abort_check,
            vision_splice=vision_splice,
            gdn_boundary_sink=gdn_boundary_sink,
            stable_prefix_len=stable_prefix_len,
        )
        prompt_eval_time = target_time
    return _emit_prefill_complete(PromptState(
        trunk_cache=cache,
        logits=logits,
        hidden=hidden,
        committed_mtp_cache=mtp_history_cache,
        token_prefix=prompt_tuple,
        prompt_eval_time_s=prompt_eval_time,
        prompt_mtp_history_time_s=prompt_history_time,
        mtp_history_policy=mtp_history_policy,
        mtp_history_window_tokens=mtp_history_window_tokens,
        mtp_history_position_base=mtp_history_position_base,
        suffix_tokens=len(prompt_ids),
        cache_miss_reason=getattr(session_bank, "last_miss_reason", None)
        if session_bank is not None
        else None,
        gdn_boundaries=list(gdn_boundary_sink or []),
    ))


def _decode(tokenizer, tokens: list[int]) -> str:
    if getattr(tokenizer, "inkling_protocol", False) is True:
        from .models.inkling.protocol import completion_text

        return completion_text(tokenizer, tokens)
    return tokenizer.decode(tokens)


def _default_stop_tokens(tokenizer) -> set[int]:
    ids: set[int] = set()
    for attr in ("eos_token_id", "pad_token_id"):
        value = getattr(tokenizer, attr, None)
        if isinstance(value, int):
            ids.add(value)
    value = getattr(tokenizer, "eos_token_ids", None)
    if isinstance(value, (list, tuple, set)):
        ids.update(int(x) for x in value if isinstance(x, int))
    return ids


def _is_stop(token: int, stop_token_ids: set[int]) -> bool:
    return int(token) in stop_token_ids


def _strip_terminal_stop(tokens: list[int], stop_token_ids: set[int]) -> list[int]:
    stripped = list(tokens)
    while stripped and _is_stop(stripped[-1], stop_token_ids):
        stripped.pop()
    return stripped


def _stop_origin_for_committed(
    committed: list[int],
    stop_token_ids: set[int],
    *,
    has_correction: bool,
) -> str | None:
    """Name the commit path of the first stop token in a committed block.

    ``committed`` is ``[primary, *accepted_drafts]`` plus, when
    ``has_correction``, the residual correction at the tail (#414
    telemetry: an early ``finish_reason=stop`` must be attributable to the
    exact speculative branch that emitted it).
    """

    for index, token in enumerate(committed):
        if _is_stop(token, stop_token_ids):
            if index == 0:
                return "primary"
            if has_correction and index == len(committed) - 1:
                return "residual_correction"
            return "accepted_draft"
    return None


def _truncate_after_first_stop(
    tokens: list[int], stop_token_ids: set[int]
) -> list[int]:
    for index, token in enumerate(tokens):
        if _is_stop(token, stop_token_ids):
            return list(tokens[: index + 1])
    return list(tokens)


def _logits_to_numpy(logits: mx.array) -> np.ndarray:
    logits = logits.astype(mx.float32)
    _eval(logits)
    arr = np.asarray(logits, dtype=np.float32).astype(np.float64)
    return arr.reshape(-1)


def _distribution_from_mlx_logits(
    logits: mx.array,
    config: SamplerConfig,
    *,
    token_counts: Mapping[int, int] | None = None,
    penalty_overlay: Mapping[int, float] | None = None,
) -> np.ndarray | SparseDistribution:
    sparse = sparse_distribution_from_mlx_logits(
        logits, config, token_counts=token_counts, penalty_overlay=penalty_overlay
    )
    if sparse is not None:
        return sparse
    return dense_distribution_from_logits(
        _logits_to_numpy(logits),
        config,
        token_counts=token_counts,
        penalty_overlay=penalty_overlay,
    )


def _distributions_from_mlx_logits(
    logits: mx.array,
    config: SamplerConfig,
) -> list[np.ndarray | SparseDistribution] | None:
    sparse = sparse_distributions_from_mlx_logits(logits, config)
    if sparse is not None:
        return list(sparse)
    return None


def _batched_distributions_from_mlx_logits(
    logits: mx.array,
    config: SamplerConfig,
) -> BatchedSparseDistributions | None:
    return batched_sparse_distributions_from_mlx_logits(logits, config)


def _batched_target_distributions(
    bank: Any,
    verify_logits: mx.array,
    accept_logits: mx.array,
    target_logits: mx.array,
    rows: int,
    config: SamplerConfig,
) -> BatchedSparseDistributions | None:
    """The batched support read of a round's verify rows.

    When the verify step read the support of its own logits and the round
    samples from those very logits (no grammar mask, no penalty overlay made
    another array of them), that read is the answer and nothing more is asked
    of the GPU. Otherwise, and whenever that read gives a row back, the usual
    read of ``target_logits``.
    """

    if bank is not None and accept_logits is verify_logits:
        read = getattr(bank, "step_read_distributions", None)
        batch = read(verify_logits, config, rows) if read is not None else None
        if batch is not None:
            return batch
    return _batched_distributions_from_mlx_logits(target_logits, config)


def _round_reads_totals() -> dict[str, Any]:
    """Process totals of the reads a round makes after its verify forward and
    in its draft steps, by the path that served them."""

    selected = selected_read_report()
    in_step = step_read_report()
    drafts = _qwen4_sampled_chain.launch_report()
    return {
        # Accept reads (and sampled plain-decode reads) by the selection
        # kernels, and those given back to the full sort, by reason.
        "target_reads_by_selection": selected["served"] + in_step["served"],
        # Of those, the reads the verify step made itself (no second trip to
        # the GPU), the rounds it gave back to the usual read, and why it is
        # off if it is.
        "target_reads_in_verify_step": in_step["served"],
        "verify_step_reads_given_back": in_step["declined"],
        "verify_step_read_off_reason": in_step["off_reason"],
        "target_reads_sorted": selected["declined"],
        "selection_off_reason": selected["off_reason"],
        "draft_reads_by_selection": drafts["supports_by_selection"],
        "draft_picks_in_one_launch": drafts["picks_in_one_launch"],
        "draft_pick_off_reason": drafts["pick_off_reason"],
        # Draft depths handed to the GPU after the depth before them finished,
        # so their writes into the draft head's cache landed in place
        # (qwen4_draft_device_chain.writes_wait).
        "draft_depths_waited_for_in_place_writes": drafts["depths_waited_for_in_place_writes"],
    }


def _round_reads_since(before: dict[str, Any]) -> dict[str, Any]:
    now = _round_reads_totals()
    report: dict[str, Any] = {}
    for name, value in now.items():
        if isinstance(value, int):
            report[name] = value - int(before.get(name) or 0)
        elif isinstance(value, dict):
            earlier = before.get(name) or {}
            report[name] = {
                reason: count - int(earlier.get(reason, 0))
                for reason, count in value.items()
                if count - int(earlier.get(reason, 0))
            }
        else:
            report[name] = value
    return report


def _point_mass_block_accept(
    block_logits: mx.array,
    block: Sequence[int],
    sampler: SamplerConfig,
    rng: np.random.Generator,
) -> tuple[int, int | None]:
    """Sampled acceptance of a context-copy block, in block order.

    Each copied token is a point-mass proposal, so it is accepted with the
    target's own shaped probability of that token, and the first rejection
    draws the correction from the residual (the target with that token's mass
    removed, renormalized). That is the probability-ratio contract of the MTP
    verify path: the emitted stream follows the target sampling distribution
    exactly at any temperature. Row ``i`` of ``block_logits`` scores
    ``block[i]``.

    The target rows are read from the device a chunk at a time
    (``sparse_distribution_rows_from_mlx_logits``: 8 rows at the Qwen 3.5+
    vocabulary) instead of one read per examined row, which a 24-token block
    used to pay up to 24 times; a fully accepted 24-token block now costs 3
    reads, and a rejection stops the reading at its own chunk. Row ``i`` is
    exactly the per-row reader's distribution for that row, the host
    arithmetic runs only for the rows examined, and the generator is drawn in
    the same order (one uniform per examined token, then the correction), so
    the accepted count, the correction and the generator state afterwards are
    those of the per-row loop.

    Returns ``(accepted, correction)``; ``correction`` is None when every
    copied token was accepted.
    """

    if not block:
        return 0, None
    vocab = int(block_logits.shape[-1])
    rows = sparse_distribution_rows_from_mlx_logits(
        block_logits[: len(block)], sampler
    )
    accepted = 0
    for index, drafted in enumerate(block):
        if rows is not None:
            target_p = rows[index]
        else:
            target_p = _distribution_from_mlx_logits(
                block_logits[index], sampler, token_counts=None
            )
        draft_q = SparseDistribution(
            np.array([int(drafted)], dtype=np.int64),
            np.array([1.0], dtype=np.float64),
            vocab,
        )
        accept_prob = compute_acceptance_probability(target_p, draft_q, int(drafted))
        if float(rng.random()) <= accept_prob:
            accepted += 1
            continue
        return accepted, int(
            sample_from_distribution(residual_distribution(target_p, draft_q), rng)
        )
    return accepted, None


def _validate_target_prefix_sampler_request(config: SamplerConfig) -> None:
    """Reject an unsupported external target-prefix sampler before prompt work."""
    if (
        config.temperature > 0
        and int(config.top_k or 0) <= 0
        and 0 < config.top_p < 1.0
    ):
        raise RuntimeError(
            "target_prefix verification requires top-k sampling or top_p=1"
        )
    if (
        config.temperature > 0
        and 0 < config.top_p < 1.0
        and int(config.top_k or 0) > MAX_DEVICE_TOP_K_ORDER
    ):
        raise RuntimeError(
            "target_prefix verification requires top_k <= "
            f"{MAX_DEVICE_TOP_K_ORDER} when top_p < 1"
        )


def _sample_from_logits(
    logits: mx.array,
    config: SamplerConfig,
    rng: np.random.Generator,
    *,
    token_counts: Mapping[int, int] | None = None,
    penalty_overlay: Mapping[int, float] | None = None,
) -> tuple[int, np.ndarray | SparseDistribution | None]:
    if config.temperature <= 0:
        if penalty_overlay or (
            token_counts and (config.presence_penalty or config.frequency_penalty)
        ):
            logits = apply_penalties_mlx(
                logits.reshape(-1),
                token_counts,
                config.presence_penalty,
                config.frequency_penalty,
                penalty_overlay=penalty_overlay,
            )
        # argmax of a NaN row is token 0 (``!``); two tiny reductions in the
        # same eval keep the greedy lane as loud as the sampled one. -inf on
        # its own is legitimate (grammar masks, penalties); NaN anywhere or a
        # non-finite maximum (+inf, or every token masked) is the fault.
        chosen = mx.argmax(logits, axis=-1)
        bad = mx.logical_or(mx.any(mx.isnan(logits)), mx.isinf(mx.max(logits)))
        _eval(chosen, bad)
        if bool(bad.item()):
            row = np.asarray(logits.astype(mx.float32))
            raise non_finite_logits_error(row, "greedy argmax")
        return int(chosen.item()), None
    probs = _distribution_from_mlx_logits(
        logits, config, token_counts=token_counts, penalty_overlay=penalty_overlay
    )
    return sample_from_distribution(probs, rng), probs


class ClientControlledDraw:
    """A request's ``logit_bias``, ``repetition_penalty`` and ``min_p`` on every row it draws.

    Order (the common server convention): the bias on the raw logits; the repetition
    penalty on every token of the prompt and of the completion so far (a positive logit
    divided by the penalty, a negative one multiplied); then ``_sample_from_logits``'s
    presence/frequency penalties, temperature and top-k/top-p; then ``min_p`` on the shaped
    distribution. Neutral controls never construct one (``client_controls`` is empty), so
    requests without them keep their exact draws. ``observe`` adds a token drawn elsewhere
    to the repetition history; ``draw`` observes its own.
    """

    def __init__(self, config: SamplerConfig, prompt_ids: Sequence[int]):
        self.config = config
        self.names = client_controls(config)
        self.penalty = float(config.repetition_penalty)
        self._prompt = prompt_ids
        self._seen: np.ndarray | None = None
        self._bias: tuple[mx.array, mx.array] | None = None
        self._vocab: int | None = None
        self._early: list[int] = []  # tokens observed before the first row fixed the vocabulary

    def _prepare(self, vocab: int) -> None:
        self._vocab = vocab
        if self.penalty != 1.0:
            seen = np.zeros(vocab, dtype=bool)
            ids = np.asarray(list(self._prompt) + self._early, dtype=np.int64)
            seen[ids[(ids >= 0) & (ids < vocab)]] = True
            self._seen = seen
        # A bias on an id the vocabulary does not have can change no draw.
        pairs = [(t, b) for t, b in self.config.logit_bias if 0 <= t < vocab]
        if pairs:
            self._bias = (mx.array([t for t, _ in pairs], dtype=mx.int32),
                          mx.array([b for _, b in pairs], dtype=mx.float32))

    def logits(self, row: mx.array) -> mx.array:
        if self._vocab is None:
            self._prepare(int(row.shape[-1]))
        out = row.reshape(-1).astype(mx.float32)
        if self._bias is not None:
            out = out.at[self._bias[0]].add(self._bias[1])
        if self._seen is not None:
            penalised = mx.where(out > 0, out / self.penalty, out * self.penalty)
            out = mx.where(mx.array(self._seen), penalised, out)
        return out.reshape(row.shape)

    def rows(self, logits: mx.array, proposals: mx.array | None = None, *, defer_min_p=False) -> mx.array:
        """The rows a device decision draws from, with this request's controls: ``(W, V)``
        float32, lazy, so a round with client controls is decided on the GPU by the same law
        as one without them (the ratio rule's exactness holds for any target law).

        Row ``j`` gets the bias and the repetition penalty by ``logits``' own float32
        operations, with the panel's first ``j`` proposals counted as seen: row ``j`` is the
        law after them, so they are part of the completion it continues. ``min_p`` (at a
        temperature above 0) becomes a floor: a token is set to ``-inf`` when
        ``l - max(l) < T ln(min_p)``, which is ``min_p_filter``'s test ``p >= min_p * p_max``
        on the tempered softmax, decided in float32 (the device round's law precision). With
        top-k or top-p the caller defers the floor to the kernel that applies their cut.
        NaN and infinite entries are left as they are, so an invalid row is still refused. ``observe`` must have seen every token the request emitted.
        """
        vocab = int(logits.shape[-1])
        if self._vocab is None:
            self._prepare(vocab)
        out = logits.reshape(-1, vocab).astype(mx.float32)
        width = int(out.shape[0])
        if self._bias is not None:
            out = out + mx.zeros((vocab,), mx.float32).at[self._bias[0]].add(self._bias[1])
        if self._seen is not None:
            seen = mx.broadcast_to(mx.array(self._seen)[None, :], (width, vocab))
            if proposals is not None and width > 1:
                ids = proposals.reshape(-1)[: width - 1].astype(mx.int32)
                hits = mx.arange(vocab, dtype=mx.int32)[None, :] == ids[:, None]
                earlier = mx.cumsum(hits.astype(mx.int32), axis=0) > 0
                seen = mx.logical_or(seen, mx.concatenate([mx.zeros((1, vocab), mx.bool_), earlier]))
            penalised = mx.where(out > 0, out / self.penalty, out * self.penalty)
            out = mx.where(seen, penalised, out)
        temperature = float(self.config.temperature or 0.0)
        if not defer_min_p and temperature > 0 and self.config.min_p > 0:
            # The smallest float32 at or above T ln(min_p): for a gap that float32 holds exactly
            # (Sterbenz: every token within a factor 2 of a positive maximum) the test is exact.
            floor = temperature * float(np.log(float(self.config.min_p)))
            floor32 = np.float32(floor)
            if float(floor32) < floor:
                floor32 = np.nextafter(floor32, np.float32(np.inf))
            keep = mx.logical_or(out - mx.max(out, axis=-1, keepdims=True) >= float(floor32),
                                 mx.logical_not(mx.isfinite(out)))
            out = mx.where(keep, out, -mx.inf)
        return out

    def shape_scores(self, scores: mx.array, temperature: float, *, defer_min_p=False) -> mx.array:
        """A drafter's capped score rows ``(R, V)`` with this request's bias and min-p floor
        (relative to each row's own maximum at ``temperature``), float32, lazy: proposals drawn
        from the shaped law skip tokens the target law excludes (a banned id, the min-p tail).
        Efficiency only: the ratio rule is exact for any proposal law, and the device round
        decides with the law the proposals were drawn from. No repetition penalty here."""
        vocab = int(scores.shape[-1])
        if self._vocab is None:
            self._prepare(vocab)
        out = scores.astype(mx.float32)
        if self._bias is not None:
            out = out + mx.zeros((vocab,), mx.float32).at[self._bias[0]].add(self._bias[1])
        if not defer_min_p and temperature and temperature > 0 and self.config.min_p > 0:
            floor = float(temperature) * float(np.log(float(self.config.min_p)))
            keep = mx.logical_or(out - mx.max(out, axis=-1, keepdims=True) >= floor,
                                 mx.logical_not(mx.isfinite(out)))
            out = mx.where(keep, out, -mx.inf)
        return out

    def observe(self, token: int) -> None:
        if self._vocab is None:
            self._early.append(int(token))
        elif self._seen is not None and 0 <= token < self._seen.shape[0]:
            self._seen[token] = True

    def draw(
        self,
        row: mx.array,
        rng: np.random.Generator,
        *,
        token_counts: Mapping[int, int] | None = None,
        penalty_overlay: Mapping[int, float] | None = None,
    ) -> int:
        row = self.logits(row)
        if self.config.temperature > 0 and self.config.min_p > 0:
            probs = _distribution_from_mlx_logits(
                row, self.config, token_counts=token_counts, penalty_overlay=penalty_overlay
            )
            token = sample_from_distribution(min_p_filter(probs, self.config.min_p), rng)
        else:
            # Greedy keeps the argmax, which min_p never removes.
            token, _ = _sample_from_logits(
                row, self.config, rng, token_counts=token_counts, penalty_overlay=penalty_overlay
            )
        self.observe(token)
        return token


def _mx_lazy_shape(
    row: mx.array, config: SamplerConfig
) -> tuple[mx.array, mx.array, mx.array]:
    """Shape one logits row on device: ``(ids, log_weights, bad)``.

    ``ids`` are the top-k token ids ranked by value, ``log_weights`` their
    temperature-scaled logits with the entries outside the nucleus set to
    -inf (a categorical over ``log_weights`` is the shaped distribution),
    and ``bad`` a lazy scalar that is true when the row carries NaN or +inf
    (or is all -inf).

    Shaping is distribution-identical to the CPU sampler
    (``sampling.apply_top_p_top_k``): the nucleus keeps the ranked top-k
    entries whose cumulative mass BEFORE them, measured on the softmax over
    the FULL vocabulary, is below top_p, and the survivors are renormalised
    for the draw. Until 2026-09-08 the nucleus was measured on the softmax of
    the k survivors alone; that renormalisation made the mass cross top_p
    one to five tokens earlier than every other lane at the family's
    1.0/0.95/20 settings (three audits: 4-5% total variation per token), so
    Flash-Next AR was sharper than Flash-Next MTP and not a clean control.

    The top-k selection runs on the model dtype (half the bytes over the
    248k vocab); only the k survivors are cast to fp32 for temperature and
    top-p — bf16 argpartition ranks by value exactly. The full row is read
    once more for the fp32 log-normaliser and the finiteness flag; both are
    single reductions on a row the model just wrote.
    """
    k = int(config.top_k or 0)
    inv_temperature = 1.0 / max(float(config.temperature), 1e-6)
    top_idx = mx.argpartition(-row, kth=k - 1)[:k]
    top_vals = mx.take(row, top_idx).astype(mx.float32) * inv_temperature
    order = mx.argsort(-top_vals)
    ids = mx.take(top_idx, order)
    log_weights = mx.take(top_vals, order)
    bad = mx.logical_or(mx.any(mx.isnan(row)), mx.isinf(mx.max(row)))
    top_p = float(config.top_p or 1.0)
    if 0.0 < top_p < 1.0:
        # nucleus keep-rule incl. the first probability that crosses top_p,
        # on the FULL-vocabulary softmax (the reference law), not the k-slice
        log_total = mx.logsumexp(row.astype(mx.float32) * inv_temperature)
        sp = mx.exp(log_weights - log_total)
        keep_n = mx.maximum(mx.sum((mx.cumsum(sp) - sp) < top_p), 1)
        log_weights = mx.where(
            mx.arange(k) < keep_n, log_weights, mx.array(float("-inf"))
        )
    return ids, log_weights, bad


def _mx_lazy_sample(row: mx.array, config: SamplerConfig, key: mx.array) -> mx.array:
    """Device-side shaped sampling returning a LAZY scalar token array
    (shaping: :func:`_mx_lazy_shape`); a device-sampler primitive, no longer
    on the decode path.

    The randomness stream is mx.random keyed from the caller-supplied key
    instead of the numpy generator, so runs stay deterministic per key but the
    stream differs from :func:`_sample_from_logits` — which is exactly why it
    is off the decode path. Callers gate on temperature > 0 and 1 < top_k < vocab.

    A row with NaN or +inf (or all -inf) returns -1 instead of a token so a
    caller can raise NonFiniteLogitsError when it reads the value, rather than
    emitting token 0 (``!``); the check rides the same lazy graph, so a reader
    keeps its one sync per token.
    """
    ids, log_weights, bad = _mx_lazy_shape(row, config)
    local = mx.random.categorical(log_weights[None], key=key)[0]
    # argpartition ids are uint32; the sentinel needs a signed token
    token = mx.take(ids, local).astype(mx.int32)
    return mx.where(bad, mx.array(-1, dtype=mx.int32), token)


def _greedy_draft_token_and_top_values(
    logits: mx.array,
    *,
    topk: int,
) -> tuple[int, np.ndarray]:
    """Materialize greedy argmax and FP32 top-k values with one synchronization."""

    row = logits[:, -1, :][0] if logits.ndim == 3 else logits.reshape(-1)
    # Keep argmax separate because top-k indices need not preserve first-index ties.
    token_id = mx.argmax(row, axis=-1)
    k = max(2, min(int(topk), int(row.shape[-1])))
    top_values = mx.topk(row.astype(mx.float32), k=k)
    _eval(token_id, top_values)
    token = int(np.asarray(token_id).reshape(-1)[0])
    values = np.asarray(top_values, dtype=np.float32).reshape(-1)
    return token, values


def _greedy_draft_token_and_top2(logits: mx.array) -> tuple[int, float, float]:
    """Materialize one greedy token and its FP32 top-two values together."""

    token, top2 = _greedy_draft_token_and_top_values(logits, topk=2)
    return token, float(top2[-1]), float(top2[-2])


def _confidence_metrics_from_top_values(
    top_values: mx.array | np.ndarray,
) -> dict[str, float]:
    values = np.sort(np.asarray(top_values, dtype=np.float32).reshape(-1))
    if values.size < 2:
        return {"top2_margin": 0.0, "top1_prob_topk": 1.0, "entropy_topk": 0.0}
    descending = values[::-1].astype(np.float64)
    shifted = descending - float(descending[0])
    exp_values = np.exp(shifted)
    probabilities = exp_values / float(np.sum(exp_values))
    entropy = -float(
        np.sum(probabilities * np.log(np.maximum(probabilities, 1e-30)))
    )
    return {
        "top2_margin": float(values[-1] - values[-2]),
        "top1_prob_topk": float(probabilities[0]),
        "entropy_topk": entropy,
    }


def _greedy_draft_token_and_metrics(
    logits: mx.array,
    *,
    need_distribution: bool,
    topk: int = 8,
) -> tuple[int, SparseDistribution | None, dict[str, float]]:
    """Build the greedy proposal and its confidence metrics with one sync."""

    row = logits[:, -1, :][0] if logits.ndim == 3 else logits.reshape(-1)
    token, top_values = _greedy_draft_token_and_top_values(row, topk=topk)
    distribution = (
        SparseDistribution.one_hot(token, int(row.shape[-1]))
        if need_distribution
        else None
    )
    return token, distribution, _confidence_metrics_from_top_values(top_values)


def _can_combine_greedy_draft_read(
    draft_sampler: SamplerConfig,
    *,
    confidence_metrics_required: bool,
    adaptive_width_policy: Any | None,
    target_prefix_route: Any | None,
    correction_cache_enabled: bool,
    adapter_ensemble_q: bool,
    mtp_topk_reranker: Any | None,
) -> bool:
    """Limit the joint read to greedy opt-in confidence lanes."""

    return bool(
        confidence_metrics_required
        and draft_sampler.temperature <= 0
        and adaptive_width_policy is None
        and target_prefix_route is None
        and not correction_cache_enabled
        and not adapter_ensemble_q
        and mtp_topk_reranker is None
    )


def _installed_proposal_vocabulary(model):
    """The input token IDs of a globally installed reduced proposal head."""
    text = getattr(model, "language_model", model)
    head = getattr(text, "_mtplx_frspec_draft_head", None)
    ids = getattr(text, "_mtplx_frspec_ids", None)
    if head is not None and getattr(text, "_mtplx_draft_lm_head", None) is head and ids is not None:
        return np.asarray(ids), int(text._mtplx_frspec_full_vocab)
    return None, 0


def _restore_proposal_ids(token, distribution, logits_width, ids, vocab_size):
    """Map the sampled token and its proposal law through the same active head."""
    if token is None or logits_width != len(ids):
        return token, distribution
    if isinstance(distribution, SparseDistribution):
        distribution = SparseDistribution(ids[distribution.token_ids], distribution.probs, vocab_size)
    elif distribution is not None:
        distribution = SparseDistribution(ids, np.asarray(distribution, dtype=np.float64), vocab_size)
    return int(ids[token]), distribution


def _sample_draft_from_logits(
    logits: mx.array,
    config: SamplerConfig,
    rng: np.random.Generator,
    *,
    need_distribution: bool,
) -> tuple[int, np.ndarray | SparseDistribution | None]:
    if config.temperature > 0:
        return _sample_from_logits(logits, config, rng)
    _eval(logits)
    token = int(mx.argmax(logits, axis=-1).item())
    if not need_distribution:
        return token, None
    return token, SparseDistribution.one_hot(token, int(logits.shape[-1]))


def _fixed_width_draft_reader(
    draft_logits: mx.array,
    config: SamplerConfig,
    rng: np.random.Generator,
    *,
    need_distribution: bool,
) -> tuple[int, np.ndarray | SparseDistribution | None, bool]:
    token, distribution = _sample_draft_from_logits(
        draft_logits[:, -1, :][0],
        config,
        rng,
        need_distribution=need_distribution,
    )
    return token, distribution, False


def _adaptive_tail_k1_draft_reader(
    draft_logits: mx.array,
    config: SamplerConfig,
    rng: np.random.Generator,
    *,
    need_distribution: bool,
) -> tuple[int, np.ndarray | SparseDistribution | None, bool]:
    token, distribution = _sample_draft_from_logits(
        draft_logits[:, -1, :][0],
        config,
        rng,
        need_distribution=need_distribution,
    )
    return token, distribution, False


def _adaptive_tail_k2_draft_reader(
    draft_logits: mx.array,
    config: SamplerConfig,
    rng: np.random.Generator,
    *,
    need_distribution: bool,
) -> tuple[int, np.ndarray | SparseDistribution | None, bool]:
    token, distribution = _sample_draft_from_logits(
        draft_logits[:, -1, :][0],
        config,
        rng,
        need_distribution=need_distribution,
    )
    return token, distribution, False


def _adaptive_full_k3_draft_reader(
    draft_logits: mx.array,
    config: SamplerConfig,
    rng: np.random.Generator,
    *,
    depth_index: int,
    need_distribution: bool,
    decision_margins: list[float],
    margin_stops: tuple[Callable[[float], bool], Callable[[float], bool]],
) -> tuple[int, np.ndarray | SparseDistribution | None, bool]:
    if depth_index < 2:
        token, top1, top2 = _greedy_draft_token_and_top2(draft_logits)
        margin = float(top1 - top2)
        decision_margins.append(margin)
        distribution = (
            SparseDistribution.one_hot(token, int(draft_logits.shape[-1]))
            if need_distribution
            else None
        )
        return token, distribution, margin_stops[depth_index](margin)
    token, distribution = _sample_draft_from_logits(
        draft_logits[:, -1, :][0],
        config,
        rng,
        need_distribution=need_distribution,
    )
    return token, distribution, False


def _effective_draft_sampler(
    sampler: SamplerConfig,
    draft_sampler: SamplerConfig | None,
) -> SamplerConfig:
    """Mirror the target sampler when no draft sampler was provided.

    A provided draft sampler passes through UNTOUCHED: the server-side
    resolver (mtplx.server.openai._resolve_draft_sampler_for_request) owns
    the MTPLX_DRAFT_TEMPERATURE_SCALE knob and applies it BEFORE stamping
    telemetry, so the stamped draft temperature is the temperature the
    engine actually drafts with. Rescaling here again would double-apply
    the knob and make every stamp a lie (the pre-2.8 desync).
    """
    return draft_sampler or sampler


def _sample_adapter_ensemble_q(
    base_logits: mx.array,
    adapter_logits: mx.array,
    *,
    epsilon: float,
    rng: np.random.Generator,
) -> tuple[int, SparseDistribution, dict[str, Any]]:
    """Sample a two-candidate exact proposal q from base and adapter argmaxes."""
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("adapter ensemble epsilon must be in [0, 1]")
    _eval(base_logits, adapter_logits)
    base_token = int(mx.argmax(base_logits, axis=-1).item())
    adapter_token = int(mx.argmax(adapter_logits, axis=-1).item())
    vocab_size = int(adapter_logits.shape[-1])
    if adapter_token == base_token or epsilon <= 0.0:
        q = SparseDistribution.one_hot(base_token, vocab_size)
        token = base_token
        selected = "shared"
    elif epsilon >= 1.0:
        q = SparseDistribution.one_hot(adapter_token, vocab_size)
        token = adapter_token
        selected = "adapter"
    else:
        q = SparseDistribution(
            np.array([base_token, adapter_token], dtype=np.int64),
            np.array([1.0 - float(epsilon), float(epsilon)], dtype=np.float64),
            vocab_size,
        )
        token = sample_from_distribution(q, rng)
        selected = "adapter" if token == adapter_token else "base"
    return (
        token,
        q,
        {
            "base_token": base_token,
            "adapter_token": adapter_token,
            "epsilon": float(epsilon),
            "changed": bool(adapter_token != base_token),
            "selected": selected,
            "q_token_ids": [int(token_id) for token_id in q.token_ids],
            "q_probs": [float(prob) for prob in q.probs],
        },
    )


def _distribution_argmax(distribution: np.ndarray | SparseDistribution) -> int:
    if isinstance(distribution, SparseDistribution):
        return int(distribution.token_ids[int(np.argmax(distribution.probs))])
    return int(np.argmax(np.asarray(distribution, dtype=np.float64)))


def _online_correction_cache_key(
    policy: str,
    *,
    depth: int,
    primary: int,
    source_token: int,
    draft_prefix: list[int],
) -> tuple[int, ...]:
    if policy == "local_prefix":
        return tuple(
            [int(depth), int(primary), *[int(token) for token in draft_prefix]]
        )
    if policy == "source_token":
        return (int(depth), int(source_token))
    if policy == "primary_source":
        return (int(depth), int(primary), int(source_token))
    raise ValueError(
        "online_correction_cache_key must be one of "
        "'local_prefix', 'source_token', or 'primary_source'"
    )


def _seed_prompt_correction_cache(
    prompt_ids: list[int],
    *,
    max_depth: int,
    min_depth: int,
    key_policy: str,
) -> tuple[dict[tuple[int, ...], int], dict[str, int]]:
    """Seed exact proposal overrides from prompt-local n-gram continuations."""
    if key_policy != "local_prefix":
        return {}, {"stores": 0, "collisions": 0, "skipped": 1}
    seeded: dict[tuple[int, ...], int] = {}
    collisions = 0
    lower = max(1, int(min_depth))
    upper = max(lower, int(max_depth))
    for depth in range(lower, upper + 1):
        if len(prompt_ids) <= depth:
            continue
        for start in range(0, len(prompt_ids) - depth):
            key = tuple(
                [int(depth), int(prompt_ids[start])]
                + [int(token) for token in prompt_ids[start + 1 : start + depth]]
            )
            if key in seeded and seeded[key] != int(prompt_ids[start + depth]):
                collisions += 1
            seeded[key] = int(prompt_ids[start + depth])
    return seeded, {
        "stores": len(seeded),
        "collisions": collisions,
        "skipped": 0,
    }


def _reset_tensor_offset_cache(cache: Any) -> None:
    for entry in cache or []:
        if hasattr(entry, "offset"):
            entry.offset = 0
        if hasattr(entry, "rollback_state"):
            entry.rollback_state = [None, None, None]


@capture_forward()
def _make_device_d2_draft_core(
    rt: MTPLXRuntime,
    hidden: mx.array,
    token_ids: mx.array,
    *,
    mtp_hidden_variant: str,
    rope_delta: int | None = None,
) -> dict[str, Any]:
    """``rope_delta``: the image delta the promoted draft cache rotates at
    (``_dense_draft_rope_delta``), None for text and released draft heads.
    The closure captures the cache's ``compile_state``, which carries it as
    an implicit input."""

    mtp_cache = rt.make_mtp_cache()
    if not qsa_mtp_outer_device_core_supported(mtp_cache):
        raise RuntimeError(
            "device-d2 outer compilation does not support QSA cache state; "
            "use the exact host draft path"
        )
    logits, draft_hidden = rt.draft_mtp(
        hidden,
        token_ids,
        mtp_cache=mtp_cache,
        return_hidden=True,
        mtp_hidden_variant=mtp_hidden_variant,
        mtp_depth=1,
    )
    _eval(logits, draft_hidden)
    promoted, failures = promote_kv_cache_offsets(mtp_cache, reserve_tokens=4)
    stamp_rope_delta(mtp_cache, rope_delta)
    _reset_tensor_offset_cache(mtp_cache)

    def draft2_fn(hidden_states, first_token_ids):
        logits1, hidden1 = rt.draft_mtp(
            hidden_states,
            first_token_ids,
            mtp_cache=mtp_cache,
            return_hidden=True,
            mtp_hidden_variant=mtp_hidden_variant,
            mtp_depth=1,
        )
        token1 = mx.argmax(logits1[:, -1, :], axis=-1).reshape(1, 1)
        logits2, _hidden2 = rt.draft_mtp(
            hidden1[:, -1:, :],
            token1,
            mtp_cache=mtp_cache,
            return_hidden=True,
            mtp_hidden_variant=mtp_hidden_variant,
            mtp_depth=2,
        )
        token2 = mx.argmax(logits2[:, -1, :], axis=-1).reshape(1, 1)
        return token1, token2

    routes = []
    compiled = mx.compile(
        traced_body()(trace_forwards(routes)(draft2_fn)),
        inputs=cache_array_tree(mtp_cache),
        outputs=cache_array_tree(mtp_cache),
    )
    smoke = compiled(hidden, token_ids)
    _eval(smoke)
    _reset_tensor_offset_cache(mtp_cache)
    return {
        "fn": compiled,
        "served_forwards": routes,
        "cache": mtp_cache,
        "promoted": promoted,
        "promotion_failures": failures,
    }


def _run_device_d2_draft_core(
    core: dict[str, Any],
    hidden: mx.array,
    primary: int,
) -> list[int]:
    _reset_tensor_offset_cache(core["cache"])
    result = core["fn"](hidden, mx.array([[primary]]))
    _eval(result)
    for routes in core.get("served_forwards", ()):
        routes.publish()
    token1, token2 = result
    return [
        int(token1.reshape(-1)[0].item()),
        int(token2.reshape(-1)[0].item()),
    ]


# Depth-N device draft core ("device"): the whole draft chain — block forward,
# head logits, and the draft sampler itself — compiled as one graph over the
# LIVE cycle cache (the committed history cache under committed policy),
# evaluated with a single sync per cycle. Unlike device-d2 it supports sampled
# drafts: each level reproduces the host sampler's q construction on device
# (temp divide, full-vocab logsumexp, top-k sort, cumulative-before top-p with
# first-token keep, renormalize, inverse-CDF draw) and emits its truncated q
# support, so the acceptance ratio and rejection residual downstream use
# exactly the distribution that proposed. Output exactness therefore holds for
# any q; the rng stream simply lives on device (per-cycle split keys).
_DEVICE_CORE_MAX_TOP_K = 32
_DEVICE_CORE_HISTORY_RESERVE = 4096


def _device_draft_q_arrays(
    row: mx.array,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
) -> tuple[mx.array, mx.array]:
    """On-device mirror of ``sparse_distribution_from_mlx_logits``.

    Returns (sorted top-k token ids, renormalized q probs over that support;
    top-p-dropped entries hold exact zeros). All ops trace under mx.compile.
    """
    flat = row.astype(mx.float32) * (1.0 / float(temperature))
    top_idx = mx.argpartition(-flat, kth=top_k - 1, axis=-1)[:top_k]
    top_vals = flat[top_idx]
    order = mx.argsort(-top_vals, axis=-1)
    top_idx = top_idx[order]
    top_vals = top_vals[order]
    if top_p >= 1.0:
        probs_full = mx.softmax(top_vals, axis=-1)
    else:
        probs_full = mx.exp(top_vals - mx.logsumexp(flat, axis=-1))
    if 0.0 < top_p < 1.0:
        before = mx.cumsum(probs_full, axis=-1) - probs_full
        keep = mx.logical_or(before < top_p, mx.arange(top_k) == 0)
        kept = mx.where(keep, probs_full, mx.zeros_like(probs_full))
    else:
        kept = probs_full
    return top_idx, kept / kept.sum()


def _device_core_state_tree(cache: Any) -> list[Any]:
    """State arrays the compiled draft chain reads and writes.

    Deliberately narrower than ``cache_array_tree``: the rollback_state
    snapshots that eager trims stash between cycles change shape every cycle
    and are never touched inside the chain, so including them would force a
    rebuild per cycle (and did).
    """
    tree: list[Any] = []
    for entry in cache or []:
        if entry is None:
            tree.append(None)
        elif hasattr(entry, "cache"):
            tree.append(entry.cache)
        else:
            tree.append(cache_array_tree([entry]))
    return tree


def _device_core_state_signature(cache: Any) -> tuple[Any, ...]:
    """Structural signature of the cache state a compiled chain depends on.

    mx arrays are immutable, so eager appends between cycles swap the leaf
    array OBJECTS while mx.compile re-reads them through the captured list
    containers — identity changes are routine and harmless. Only the leaf
    SHAPES/dtypes matter: a capacity growth (ensure_capacity swap to a larger
    buffer) changes the traced shapes and requires a rebuild.
    """
    signature: list[Any] = []

    def visit(node: Any) -> None:
        if node is None:
            return
        if hasattr(node, "shape"):
            signature.append((tuple(node.shape), str(node.dtype)))
            return
        if isinstance(node, (list, tuple)):
            for child in node:
                visit(child)
        elif isinstance(node, dict):
            for child in node.values():
                visit(child)

    visit(_device_core_state_tree(cache))
    return tuple(signature)


def _make_device_draft_core(
    rt: MTPLXRuntime,
    hidden: mx.array,
    token_ids: mx.array,
    *,
    mtp_hidden_variant: str,
    depth: int,
    mtp_cache: Any,
    draft_sampler: SamplerConfig,
    seed: int,
    rope_delta: int | None = None,
) -> dict[str, Any]:
    # FR-Spec pruned draft head: swapped in only around the inner maker's
    # warm+trace window and restored unconditionally, so legacy draft paths
    # (dense draft_q consumers index by real token id) always see the
    # full-vocab head. Inside the traced chain every sampled index is mapped
    # through the ranked id table back to a real token id; q_probs stay
    # as-is — they are the actual proposal distribution, which is what exact
    # acceptance needs. Mapping sites are width-guarded at trace time so an
    # mx.compile retrace that resolves the restored full-vocab head degrades
    # to exact full-vocab drafting, never a mismap.
    frspec_text = getattr(rt.model, "language_model", rt.model)
    frspec_head = getattr(frspec_text, "_mtplx_frspec_draft_head", None)
    if frspec_head is None:
        if os.environ.get("MTPLX_FRSPEC_DRAFT"):
            print(
                "[frspec] core swap NOT engaged: no _mtplx_frspec_draft_head "
                f"stamp on {type(frspec_text).__name__}",
                file=sys.stderr,
                flush=True,
            )
        return _make_device_draft_core_inner(
            rt,
            hidden,
            token_ids,
            mtp_hidden_variant=mtp_hidden_variant,
            depth=depth,
            mtp_cache=mtp_cache,
            draft_sampler=draft_sampler,
            seed=seed,
            rope_delta=rope_delta,
            frspec_ids=None,
            frspec_full_vocab=0,
        )
    print("[frspec] core swap ENGAGED (pruned draft head active)", file=sys.stderr, flush=True)
    saved_head = getattr(frspec_text, "_mtplx_draft_lm_head", None)
    frspec_text._mtplx_draft_lm_head = frspec_head
    try:
        return _make_device_draft_core_inner(
            rt,
            hidden,
            token_ids,
            mtp_hidden_variant=mtp_hidden_variant,
            depth=depth,
            mtp_cache=mtp_cache,
            draft_sampler=draft_sampler,
            seed=seed,
            rope_delta=rope_delta,
            frspec_ids=getattr(frspec_text, "_mtplx_frspec_ids", None),
            frspec_full_vocab=int(
                getattr(frspec_text, "_mtplx_frspec_full_vocab", 0)
            ),
        )
    finally:
        frspec_text._mtplx_draft_lm_head = saved_head


@capture_forward()
def _make_device_draft_core_inner(
    rt: MTPLXRuntime,
    hidden: mx.array,
    token_ids: mx.array,
    *,
    mtp_hidden_variant: str,
    depth: int,
    mtp_cache: Any,
    draft_sampler: SamplerConfig,
    seed: int,
    frspec_ids: mx.array | None,
    frspec_full_vocab: int,
    rope_delta: int | None = None,
) -> dict[str, Any]:
    temperature = float(draft_sampler.temperature)
    top_k = int(draft_sampler.top_k)
    top_p = float(draft_sampler.top_p)
    greedy = temperature <= 0

    base_offset = _mtp_cache_offset(mtp_cache)
    promoted, failures = promote_kv_cache_offsets(
        mtp_cache,
        reserve_tokens=depth + 2,
        initial_reserve_tokens=_DEVICE_CORE_HISTORY_RESERVE,
    )
    # An admitted image request: the promoted history cache rotates at
    # offset + delta, read by the traced chain through its compile_state.
    stamp_rope_delta(mtp_cache, rope_delta)
    # Warm one forward per level so every module and cache view is built
    # before tracing, then trim the warm entries back off the live history.
    warm_hidden, warm_tok = hidden, token_ids
    for level in range(1, depth + 1):
        warm_logits, warm_h = rt.draft_mtp(
            warm_hidden,
            warm_tok,
            mtp_cache=mtp_cache,
            return_hidden=True,
            mtp_hidden_variant=mtp_hidden_variant,
            mtp_depth=level,
        )
        warm_tok = mx.argmax(warm_logits[:, -1, :], axis=-1)
        if frspec_ids is not None and int(warm_logits.shape[-1]) == int(
            frspec_ids.shape[0]
        ):
            warm_tok = mx.take(frspec_ids, warm_tok)
        warm_tok = warm_tok.reshape(1, 1)
        warm_hidden = warm_h[:, -1:, :]
    _eval(warm_tok, warm_hidden)
    vocab_size = int(warm_logits.shape[-1])
    _rollback_mtp_cache(mtp_cache, base_offset)

    def chain_fn(hidden_states, first_token_ids, level_keys):
        h, tok = hidden_states, first_token_ids
        tokens: list[mx.array] = []
        q_ids: list[mx.array] = []
        q_probs: list[mx.array] = []
        for level in range(1, depth + 1):
            logits_level, hidden_level = rt.draft_mtp(
                h,
                tok,
                mtp_cache=mtp_cache,
                return_hidden=True,
                mtp_hidden_variant=mtp_hidden_variant,
                mtp_depth=level,
            )
            row = logits_level[:, -1, :].reshape(-1)
            frspec_mapped = frspec_ids is not None and int(row.shape[0]) == int(
                frspec_ids.shape[0]
            )
            if greedy:
                next_tok = mx.argmax(row, axis=-1)
                if frspec_mapped:
                    next_tok = mx.take(frspec_ids, next_tok)
                next_tok = next_tok.reshape(1, 1)
            else:
                top_idx, q_norm = _device_draft_q_arrays(
                    row,
                    temperature=temperature,
                    top_k=min(top_k, vocab_size),
                    top_p=top_p,
                )
                if frspec_mapped:
                    top_idx = mx.take(frspec_ids, top_idx)
                cdf = mx.cumsum(q_norm, axis=-1)
                u = mx.random.uniform(key=level_keys[level - 1])
                pick = mx.minimum(
                    (cdf <= u).sum(), int(top_idx.shape[0]) - 1
                ).astype(mx.int32)
                next_tok = top_idx[pick].reshape(1, 1)
                q_ids.append(top_idx)
                q_probs.append(q_norm)
            tokens.append(next_tok)
            h = hidden_level[:, -1:, :]
            tok = next_tok
        return tuple(tokens + q_ids + q_probs)

    routes = []
    compiled = mx.compile(
        traced_body()(trace_forwards(routes)(chain_fn)),
        inputs=_device_core_state_tree(mtp_cache),
        outputs=_device_core_state_tree(mtp_cache),
    )
    smoke_keys = mx.random.split(mx.random.key(int(seed) & 0x7FFFFFFF), depth)
    smoke = compiled(hidden, token_ids, smoke_keys)
    _eval(smoke)
    _rollback_mtp_cache(mtp_cache, base_offset)
    return {
        "fn": compiled,
        "served_forwards": routes,
        "depth": depth,
        "greedy": greedy,
        # Distribution DOMAIN, not logits width: with the FR-Spec pruned head
        # the chain emits REAL token ids (mapped through the ranked table),
        # so SparseDistribution/one_hot/to_dense must span the full vocab.
        "vocab_size": (
            frspec_full_vocab
            if frspec_ids is not None and frspec_full_vocab > 0
            else vocab_size
        ),
        "frspec": bool(frspec_ids is not None),
        "promoted": promoted,
        "promotion_failures": failures,
        "state_signature": _device_core_state_signature(mtp_cache),
    }


def _run_device_draft_core(
    core: dict[str, Any],
    hidden: mx.array,
    primary: int,
    *,
    seed: int,
) -> tuple[list[int], list[SparseDistribution | None]]:
    depth = int(core["depth"])
    level_keys = mx.random.split(mx.random.key(int(seed) & 0x7FFFFFFF), depth)
    result = core["fn"](hidden, mx.array([[primary]]), level_keys)
    _eval(result)
    for routes in core.get("served_forwards", ()):
        routes.publish()
    tokens = [int(t.reshape(-1)[0].item()) for t in result[:depth]]
    if core["greedy"]:
        return tokens, [
            SparseDistribution.one_hot(token, core["vocab_size"]) for token in tokens
        ]
    dists: list[SparseDistribution | None] = []
    for ids, probs in zip(result[depth : 2 * depth], result[2 * depth : 3 * depth]):
        ids_np = np.asarray(ids, dtype=np.int64).reshape(-1)
        probs_np = np.asarray(probs, dtype=np.float64).reshape(-1)
        keep = probs_np > 0
        kept_probs = probs_np[keep]
        dists.append(
            SparseDistribution(
                ids_np[keep],
                kept_probs / kept_probs.sum(),
                core["vocab_size"],
            )
        )
    return tokens, dists


def _draft_confidence_metrics(logits: mx.array, *, topk: int = 8) -> dict[str, float]:
    k = max(2, min(int(topk), int(logits.shape[-1])))
    top_values = mx.topk(logits.astype(mx.float32), k)
    _eval(top_values)
    return _confidence_metrics_from_top_values(top_values)


def _draft_confidence_top_values(logits: mx.array, *, topk: int = 8) -> mx.array:
    """The device half of ``_draft_confidence_metrics``, handed to the GPU now
    and read after the draft's own read of the same logits.

    A draft step read its logits twice, each a trip to the GPU: the depth
    choice's top values, then the sampler's support. Scheduled here with the
    draft forward, the top values are done by the time the sampler's read
    returns (one queue, in order), so ``_confidence_metrics_from_top_values``
    on them waits for nothing. The same statements on the same logits: the
    same metrics, and the sampler's draws are untouched (class A).
    """

    k = max(2, min(int(topk), int(logits.shape[-1])))
    top_values = mx.topk(logits.astype(mx.float32), k)
    mx.async_eval(top_values)
    return top_values


def _top2_margin(logits: mx.array) -> float:
    return _draft_confidence_metrics(logits, topk=2)["top2_margin"]


def _prefill(
    rt: MTPLXRuntime,
    prompt_ids: list[int],
    *,
    return_hidden: bool,
    hidden_variant: str | None = None,
    abort_check: Callable[[], bool] | None = None,
    vision_splice: Any | None = None,
    gdn_boundary_sink: list[tuple[int, Any]] | None = None,
    stable_prefix_len: int | None = None,
):
    _reject_unwired_ple_lookahead("_prefill")
    if not prompt_ids:
        raise ValueError("prompt_ids must not be empty")

    _check_postcommit_abort(abort_check)
    cache = _make_target_prefill_cache(rt)
    target_forward_time = 0.0
    final_logits_only = _final_logits_prefill_enabled()
    capture_boundaries = (
        gdn_boundary_sink is not None and _cache_has_recurrent_entries(cache)
    )
    # An image prompt's sink records only at the plain chunk ends (see
    # _sink_cuts_forwards): no ladder, no stable edge, no in-forward capture.
    shape_boundaries = capture_boundaries and _sink_cuts_forwards(gdn_boundary_sink)

    if len(prompt_ids) > 1:
        body = prompt_ids[:-1]
        body_array = mx.array([body])
        _cold_edges: tuple[int, ...] = (
            _mandatory_prefill_edges(
                stable_prefix_len, gdn_boundary_sink, length=len(body)
            )
            if shape_boundaries
            else ()
        )
        _inforward_hooks = (
            _resolve_inforward_boundary_hooks(rt, vision_splice=vision_splice)
            if shape_boundaries
            else None
        )
        spans, _inforward_edges = _prefill_boundary_plan(
            len(body),
            capture_boundaries=shape_boundaries,
            inforward=_inforward_hooks is not None,
            tail_interval=_gdn_boundary_tail_interval(),
            mandatory_edges=_cold_edges,
        )
        for start, end in spans:
            _check_postcommit_abort(abort_check)
            chunk_array = body_array[:, start:end]
            chunk_embeddings = None
            if vision_splice is not None:
                from mtplx.vision.splice import spliced_chunk_embeddings

                chunk_embeddings = spliced_chunk_embeddings(
                    rt.embed_tokens, chunk_array, vision_splice
                )
            started = time.perf_counter()
            with (
                attention_phase("prefill"),
                _inforward_capture_scope(
                    _inforward_hooks, _inforward_edges, start, end
                ) as _capture_rows,
            ):
                prefill = _prefill_cache_only_forward(
                    rt, chunk_array, cache, input_embeddings=chunk_embeddings
                )
            _captured = _inforward_hooks[1](cache) if _capture_rows else {}
            _eval_prefill_chunk(prefill, None, cache, _captured)
            _runtime_count(rt, "prefill_chunks")
            target_forward_time += time.perf_counter() - started
            target_forward_time += _prefill_chunk_cache_cleanup(rt)
            # No hidden on this lane: a record carries the recurrent state
            # alone, as the span-end capture below does.
            _bank_inforward_boundaries(
                rt,
                gdn_boundary_sink,
                cache,
                _captured,
                _capture_rows,
                span_start=start,
                position_base=0,
                hidden_chunk=None,
            )
            del _captured
            if capture_boundaries:
                _capture_gdn_boundary(gdn_boundary_sink, end, cache)
            _check_postcommit_abort(abort_check)
            if _yield_prefill_chunk_to_higher_priority():
                _check_postcommit_abort(abort_check)
            _prefill_boundary()
        if vision_splice is not None and vision_splice.remaining() > 0:
            raise ValueError(
                "vision splice overflow: request supplied more vision rows "
                f"({vision_splice.total_rows}) than image pad tokens in the prompt"
            )

    started = time.perf_counter()
    _check_postcommit_abort(abort_check)
    with attention_phase("prefill"):
        result = rt.forward_ar(
            mx.array([[prompt_ids[-1]]]),
            cache=cache,
            return_hidden=return_hidden,
            hidden_variant=hidden_variant if return_hidden else None,
            emit_logits=True,
            logits_keep=1 if final_logits_only else None,
        )
    if return_hidden:
        logits, hidden = result
        _eval(logits, hidden)
        hidden = hidden[:, -1:, :]
    else:
        logits = result
        hidden = None
        _eval(logits)
    target_forward_time += time.perf_counter() - started
    target_forward_time += _maybe_repage_target_prefill_cache(rt, cache)
    _check_postcommit_abort(abort_check)
    return cache, logits[:, -1, :], hidden, target_forward_time


def _prefill_committed_mtp_history_streaming(
    rt: MTPLXRuntime,
    prompt_ids: list[int],
    *,
    base_hidden_variant: str = "post_norm",
    mtp_hidden_variant: str = "post_norm",
    mtp_position_mode: str = "cache",
    history_window_tokens: int | None = None,
    abort_check: Callable[[], bool] | None = None,
    chunk_callback: Callable[[dict[str, Any]], None] | None = None,
    cached_tokens: int = 0,
    chunk_started_s: float | None = None,
    vision_splice: Any | None = None,
    gdn_boundary_sink: list[tuple[int, Any]] | None = None,
    stable_prefix_len: int | None = None,
    prefill_chunk_size: int | None = None,
):
    if not prompt_ids:
        raise ValueError("prompt_ids must not be empty")

    _check_postcommit_abort(abort_check)
    cache = _make_target_prefill_cache(rt)
    mtp_history_cache = rt.make_mtp_cache()
    target_forward_time = 0.0
    prompt_history_time = 0.0
    final_logits_only = _final_logits_prefill_enabled()
    capture_boundaries = (
        gdn_boundary_sink is not None and _cache_has_recurrent_entries(cache)
    )
    # An image prompt's sink records only at the plain chunk ends (see
    # _sink_cuts_forwards): no ladder, no stable edge, no in-forward capture.
    shape_boundaries = capture_boundaries and _sink_cuts_forwards(gdn_boundary_sink)
    body = prompt_ids[:-1]
    history_start_token_index = 1
    use_absolute_positions = mtp_position_mode == "absolute"
    mtp_history_position_base = 1 if use_absolute_positions else 0
    if history_window_tokens is not None:
        window = max(1, int(history_window_tokens))
        history_start_token_index = max(1, len(prompt_ids) - window)
        mtp_history_position_base = (
            history_start_token_index if use_absolute_positions else max(0, history_start_token_index - 1)
        )

    cursor = 0
    body_array = mx.array([body]) if body else None
    prompt_array = None
    pad_prefix_counts: list[int] | None = None
    if vision_splice is not None:
        # Prefix counts of image-pad tokens let the (one-token-shifted) MTP
        # history windows read their vision rows at an explicit offset
        # without disturbing the trunk's sequential splice cursor.
        prompt_array = mx.array([prompt_ids])
        pad_prefix_counts = [0]
        pad_id = vision_splice.image_pad_token_id
        for token in prompt_ids:
            pad_prefix_counts.append(
                pad_prefix_counts[-1] + (1 if token == pad_id else 0)
            )
    _cold_edges: tuple[int, ...] = (
        _mandatory_prefill_edges(stable_prefix_len, gdn_boundary_sink, length=len(body))
        if shape_boundaries
        else ()
    )
    _inforward_hooks = (
        _resolve_inforward_boundary_hooks(rt, vision_splice=vision_splice)
        if shape_boundaries
        else None
    )
    mtp_streaming_spans, _inforward_edges = _prefill_boundary_plan(
        len(body),
        capture_boundaries=shape_boundaries,
        inforward=_inforward_hooks is not None,
        tail_interval=_gdn_boundary_tail_interval(),
        mandatory_edges=_cold_edges,
        chunk_size=prefill_chunk_size,
    )
    # A wide read's per-chunk width and pool handback (behind its switch,
    # mtplx.server.prefill_safety.PrefillWidthSteps); None keeps the plan.
    _width_steps = getattr(abort_check, "prefill_width_steps", None)
    # PLE n-gram prefill lookahead (MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD, off
    # by default). Every prompt token is known here, so a worker thread can
    # hash and page-warm chunk k+1's 32,768 sidecar rows while chunk k's
    # forward owns the GPU. The census measures those gathers as 8 host-late
    # stalls totalling 2,313 ms with the GPU fully idle.
    with _ple_prefill_lookahead_scope(rt, body, mtp_streaming_spans):
        _chunk_trace = _prefill_chunk_trace_enabled()
        for start, end in _stepped_prefill_spans(mtp_streaming_spans, _width_steps):
            _iter_started = time.perf_counter()
            _check_postcommit_abort(abort_check)
            chunk_array = body_array[:, start:end]
            chunk_len = end - start
            token_start_index = cursor + 1
            token_end_index = token_start_index + chunk_len
            needs_history_hidden = (
                history_window_tokens is None or token_end_index > history_start_token_index
            )
            chunk_embeddings = None
            if vision_splice is not None:
                from mtplx.vision.splice import spliced_chunk_embeddings

                chunk_embeddings = spliced_chunk_embeddings(
                    rt.embed_tokens, chunk_array, vision_splice
                )
            started = time.perf_counter()
            gather_before = _ple_stage_seconds()
            with (
                attention_phase("prefill"),
                _inforward_capture_scope(
                    _inforward_hooks, _inforward_edges, start, end
                ) as _capture_rows,
            ):
                if needs_history_hidden:
                    logits_chunk, hidden_chunk = rt.forward_ar(
                        chunk_array,
                        cache=cache,
                        return_hidden=True,
                        hidden_variant=base_hidden_variant,
                        emit_logits=not final_logits_only,
                        input_embeddings=chunk_embeddings,
                    )
                else:
                    hidden_chunk = None
                    logits_chunk = _prefill_cache_only_forward(
                        rt, chunk_array, cache, input_embeddings=chunk_embeddings
                    )
            _captured = (
                _inforward_hooks[1](cache) if _capture_rows else {}
            )
            _eval_prefill_chunk(logits_chunk, hidden_chunk, cache, _captured)
            chunk_wall_s = time.perf_counter() - started
            target_forward_time += chunk_wall_s
            # Cheap: two perf_counter reads and one dict per chunk.  The PLE
            # gather is a host stall INSIDE the chunk's wall, so recording both
            # separates "the GPU was slow" from "the host was late".
            _record_prefill_chunk(
                start=float(start),
                end=float(end),
                wall_s=chunk_wall_s,
                ple_gather_s=_ple_stage_seconds() - gather_before,
            )
            _runtime_count(rt, "prefill_chunks")
            _history_before = prompt_history_time
            if chunk_callback is not None:
                try:
                    now = time.perf_counter()
                    phase_start = chunk_started_s if chunk_started_s is not None else started
                    chunk_elapsed = max(0.0, now - started)
                    elapsed = max(0.0, now - phase_start)
                    tokens_done = int(cursor + chunk_len)
                    chunk_tok_s = (
                        float(chunk_len) / chunk_elapsed
                        if chunk_elapsed > 0.0
                        else None
                    )
                    cumulative_tok_s = (
                        float(tokens_done) / elapsed
                        if elapsed > 0.0 and tokens_done > 0
                        else None
                    )
                    chunk_callback(
                        {
                            "phase": "chunk",
                            "tokens_done": tokens_done,
                            "tokens_total": int(len(prompt_ids)),
                            "cached_tokens": int(cached_tokens),
                            "elapsed_s": elapsed,
                            "prefill_tok_s": cumulative_tok_s,
                            "cumulative_prefill_tok_s": cumulative_tok_s,
                            "prefill_wall_tok_s": cumulative_tok_s,
                            "live_prefill_tok_s": (
                                chunk_tok_s if chunk_tok_s is not None else cumulative_tok_s
                            ),
                            "chunk_size": int(chunk_len),
                            "chunk_elapsed_s": chunk_elapsed,
                            "chunk_prefill_tok_s": chunk_tok_s,
                        }
                    )
                except Exception:
                    pass
            _check_postcommit_abort(abort_check)

            if hidden_chunk is not None:
                token_ids = prompt_ids[token_start_index : token_start_index + chunk_len]
                slice_start = max(0, history_start_token_index - token_start_index)
                if slice_start < len(token_ids):
                    sliced_token_ids = token_ids[slice_start:]
                    sliced_hidden = hidden_chunk[
                        :,
                        slice_start : slice_start + len(sliced_token_ids),
                        :,
                    ]
                    history_embeddings = None
                    if vision_splice is not None and pad_prefix_counts is not None:
                        window_start = token_start_index + slice_start
                        window_end = window_start + len(sliced_token_ids)
                        if (
                            pad_prefix_counts[window_end]
                            > pad_prefix_counts[window_start]
                        ):
                            from mtplx.vision.splice import (
                                spliced_embeddings_for_window,
                            )

                            history_embeddings = spliced_embeddings_for_window(
                                rt.embed_tokens,
                                prompt_array[:, window_start:window_end],
                                vision_splice,
                                rows_before=pad_prefix_counts[window_start],
                            )
                    prompt_history_time += _append_mtp_history(
                        rt,
                        mtp_history_cache,
                        sliced_hidden,
                        sliced_token_ids,
                        phase="prefill",
                        mtp_hidden_variant=mtp_hidden_variant,
                        position_offset=(
                            token_start_index + slice_start
                            if use_absolute_positions
                            else token_start_index + slice_start - 1
                            if history_window_tokens is not None
                            else None
                        ),
                        force_eval=True,
                        input_embeddings=history_embeddings,
                    )
                    _check_postcommit_abort(abort_check)
            _inforward_started = time.perf_counter()
            _inforward_banked = _bank_inforward_boundaries(
                rt,
                gdn_boundary_sink,
                cache,
                _captured,
                _capture_rows,
                span_start=start,
                position_base=0,
                hidden_chunk=hidden_chunk,
            )
            _inforward_s = time.perf_counter() - _inforward_started
            del _captured
            cursor += chunk_len
            boundary_hidden = (
                hidden_chunk[:, -1:, :] if hidden_chunk is not None else None
            )
            del hidden_chunk
            del logits_chunk
            _cleanup_s = (
                _width_steps.empty_pool()
                if _width_steps is not None
                else _prefill_chunk_cache_cleanup(rt)
            )
            target_forward_time += _cleanup_s
            _boundary_started = time.perf_counter()
            if capture_boundaries:
                _capture_gdn_boundary(
                    gdn_boundary_sink, cursor, cache, hidden_last=boundary_hidden
                )
            _boundary_s = time.perf_counter() - _boundary_started + _inforward_s
            del boundary_hidden
            _check_postcommit_abort(abort_check)
            if _chunk_trace:
                _annotate_prefill_chunk(
                    mtp_history_s=prompt_history_time - _history_before,
                    cleanup_s=_cleanup_s,
                    boundary_s=_boundary_s,
                    inforward_boundaries=float(_inforward_banked),
                    iter_s=time.perf_counter() - _iter_started,
                    **_prefill_chunk_memory_fields(),
                )
            if _yield_prefill_chunk_to_higher_priority():
                _check_postcommit_abort(abort_check)

    started = time.perf_counter()
    _check_postcommit_abort(abort_check)
    with attention_phase("prefill"):
        logits, hidden = rt.forward_ar(
            mx.array([[prompt_ids[-1]]]),
            cache=cache,
            return_hidden=True,
            hidden_variant=base_hidden_variant,
            emit_logits=True,
            logits_keep=1 if final_logits_only else None,
        )
    _eval(logits, hidden)
    _final_token_s = time.perf_counter() - started
    target_forward_time += _final_token_s
    _repage_s = _maybe_repage_target_prefill_cache(rt, cache)
    target_forward_time += _repage_s
    if _width_steps is not None:
        # The read's last handback, before decode starts with its own pool.
        target_forward_time += _width_steps.empty_pool()
    _check_postcommit_abort(abort_check)
    if _prefill_chunk_trace_enabled():
        _emit_prefill_chunk_trace(
            "committed_mtp_history_streaming",
            prompt_tokens=len(prompt_ids),
            target_forward_s=target_forward_time,
            mtp_history_s=prompt_history_time,
            final_token_s=_final_token_s,
            repage_s=_repage_s,
        )
    return (
        cache,
        logits[:, -1, :],
        hidden[:, -1:, :],
        mtp_history_cache,
        target_forward_time,
        prompt_history_time,
        mtp_history_position_base,
    )


def _prefill_with_hidden_sequence(
    rt: MTPLXRuntime,
    prompt_ids: list[int],
    *,
    hidden_variant: str,
    vision_splice: Any | None = None,
):
    _reject_unwired_ple_lookahead("_prefill_with_hidden_sequence")
    if not prompt_ids:
        raise ValueError("prompt_ids must not be empty")

    # Partitioning contract: every cold-prefill lane must forward the prompt
    # as chunked body + final token alone (M=1), exactly like _prefill and the
    # sustained streaming lane. KV/GDN writes are GEMM-shape-sensitive at the
    # bf16 ulp level, so a lane that folds the last token into the prompt
    # window builds a cache that disagrees with generate_ar's by one ulp —
    # enough to flip greedy argmax at a near-tie row and break temp-0
    # AR/MTP exactness (Speed-V2 4886-vs-15705 flip, 2026-08-11).
    cache = _make_target_prefill_cache(rt)
    target_forward_time = 0.0
    final_logits_only = _final_logits_prefill_enabled()
    hidden_parts: list = []
    body = prompt_ids[:-1]
    if body:
        body_array = mx.array([body])
        for start, end in _iter_prefill_chunk_spans(len(body)):
            chunk_array = body_array[:, start:end]
            chunk_embeddings = None
            if vision_splice is not None:
                from mtplx.vision.splice import spliced_chunk_embeddings

                chunk_embeddings = spliced_chunk_embeddings(
                    rt.embed_tokens, chunk_array, vision_splice
                )
            started = time.perf_counter()
            with attention_phase("prefill"):
                chunk_logits, chunk_hidden = rt.forward_ar(
                    chunk_array,
                    cache=cache,
                    return_hidden=True,
                    hidden_variant=hidden_variant,
                    emit_logits=not final_logits_only,
                    input_embeddings=chunk_embeddings,
                )
            if chunk_logits is None:
                _eval(chunk_hidden)
            else:
                _eval(chunk_logits, chunk_hidden)
            _runtime_count(rt, "prefill_chunks")
            target_forward_time += time.perf_counter() - started
            target_forward_time += _prefill_chunk_cache_cleanup(rt)
            hidden_parts.append(chunk_hidden)
            _yield_prefill_chunk_to_higher_priority()
            _prefill_boundary()
    if vision_splice is not None and vision_splice.remaining() > 0:
        # Same contract as _prefill: the final prompt token is forwarded
        # without embeddings, so it may never be an image pad slot.
        raise ValueError(
            "vision splice overflow: request supplied more vision rows "
            f"({vision_splice.total_rows}) than image pad tokens in the "
            "prompt body"
        )
    started = time.perf_counter()
    with attention_phase("prefill"):
        logits, final_hidden = rt.forward_ar(
            mx.array([[prompt_ids[-1]]]),
            cache=cache,
            return_hidden=True,
            hidden_variant=hidden_variant,
            emit_logits=True,
            logits_keep=1 if final_logits_only else None,
        )
    _eval(logits, final_hidden)
    target_forward_time += time.perf_counter() - started
    hidden_parts.append(final_hidden[:, -1:, :])
    hidden = (
        mx.concatenate(hidden_parts, axis=1)
        if len(hidden_parts) > 1
        else hidden_parts[0]
    )
    target_forward_time += _maybe_repage_target_prefill_cache(rt, cache)
    return cache, logits[:, -1, :], final_hidden[:, -1:, :], hidden, target_forward_time


def _mtp_cache_offset(mtp_cache) -> int:
    if not mtp_cache:
        return 0
    return int(getattr(mtp_cache[0], "offset", 0))


def _mtp_position_offset(
    cache_offset: int,
    *,
    mode: str,
    cap: int,
    period: int,
    base: int = 0,
) -> int | None:
    """Map an MTP-cache offset to an explicit draft-side RoPE offset.

    ``None`` preserves the stock MLX behavior where the KV cache owns the
    offset. Non-default modes are proposal-only diagnostics: target verify and
    residual correction remain authoritative.
    """

    normalized = (mode or "default").strip().lower().replace("-", "_")
    offset = max(0, int(cache_offset))
    if normalized in {"", "0", "off", "false", "default", "cache"}:
        return None
    if normalized == "absolute":
        return max(0, int(base)) + offset
    if normalized in {"cap", "capped", "clamp", "clamped"}:
        if cap <= 0:
            return None
        return min(offset, int(cap))
    if normalized in {"mod", "modulo", "wrap", "wrapped"}:
        if period <= 0:
            return None
        anchor = max(0, int(base))
        if offset < anchor:
            return offset
        return anchor + ((offset - anchor) % int(period))
    raise ValueError(f"unknown MTPLX_MTP_POSITION_MODE: {mode!r}")


def _rollback_mtp_cache(mtp_cache, offset: int) -> None:
    if not mtp_cache:
        return
    for cache in mtp_cache:
        current = int(getattr(cache, "offset", 0))
        trim = max(0, current - offset)
        if trim and hasattr(cache, "trim"):
            cache.trim(trim)


def _add_timing(event: dict, key: str, elapsed_s: float) -> None:
    timings = event.setdefault("timing_s", {})
    timings[key] = timings.get(key, 0.0) + elapsed_s


def _reject_repair_breakdown(
    events: list[dict[str, Any]],
) -> tuple[dict[str, int], dict[str, float]]:
    counts: dict[str, int] = {}
    repair_times: dict[str, float] = {}
    for event in events:
        rejected_at_depth = event.get("rejected_at_depth")
        if rejected_at_depth is None:
            continue
        key = f"reject_depth_{int(rejected_at_depth)}"
        counts[key] = counts.get(key, 0) + 1
        timing = event.get("timing_s", {})
        repair_time = float(timing.get("repair_forward", 0.0))
        if repair_time:
            repair_times[key] = repair_times.get(key, 0.0) + repair_time
    return counts, repair_times


def _mean_accept_probability_by_depth(
    sums: list[float],
    drafted: list[int],
) -> list[float | None]:
    return [
        (float(total) / int(count) if count else None)
        for total, count in zip(sums, drafted)
    ]


def _append_mtp_history(
    rt: MTPLXRuntime,
    mtp_cache,
    hidden_states: mx.array,
    token_ids: list[int],
    *,
    phase: Literal["prefill", "ar_decode"],
    mtp_hidden_variant: str,
    position_offset: int | None = None,
    force_eval: bool = False,
    input_embeddings: mx.array | None = None,
) -> float:
    if not token_ids:
        return 0.0
    if hidden_states.shape[1] != len(token_ids):
        raise ValueError("hidden_states length must match token_ids length")
    if input_embeddings is not None and input_embeddings.shape[1] != len(token_ids):
        raise ValueError("input_embeddings length must match token_ids length")
    _runtime_count(rt, "mtp_history_append_calls")
    started = time.perf_counter()
    if qsa_mtp_precompute_enabled():
        precompute_and_stage_qsa_replay_caches(
            mtp_cache if mtp_cache is not None else (),
            window_tokens=len(token_ids),
        )
    with attention_phase(phase), draft_history_scope():
        hidden = rt.update_mtp_cache(
            hidden_states,
            mx.array([token_ids]),
            mtp_cache=mtp_cache,
            mtp_hidden_variant=mtp_hidden_variant,
            position_offset=position_offset,
            input_embeddings=input_embeddings,
        )
    if _env_truthy("MTPLX_LAZY_MTP_HISTORY_APPEND") and not force_eval:
        return time.perf_counter() - started
    cache_arrays = (
        mtp_history_cache_arrays(mtp_cache)
        if phase == "prefill" and mtp_history_cache_only_enabled()
        else None
    )
    if cache_arrays is not None:
        _runtime_count(rt, "mtp_history_cache_only_appends")
        _eval(*cache_arrays)
    else:
        _eval(hidden)
    return time.perf_counter() - started


# Block width of the top-K prefilter. 248,320 (the Qwen3.6 vocabulary) is
# 3,880 blocks of 64, so the real vocabulary needs no tail.
_TOP_K_PREFILTER_BLOCK = 64


def _row_logsumexp_f32(logits: mx.array) -> mx.array:
    """Per-row float32 logsumexp, shape ``[rows, 1]``."""

    return mx.logsumexp(logits.astype(mx.float32), axis=-1, keepdims=True)


def _logprobs_at(logits: mx.array, row_lse: mx.array, ids: mx.array) -> mx.array:
    """float32 logprobs of ``ids`` per row: the same ``float32(logit) - lse``
    a full log-softmax would hold at those ids, without building it."""

    return mx.take_along_axis(logits, ids, axis=-1).astype(mx.float32) - row_lse


def _exact_top_k_ids(logits: mx.array, k: int) -> mx.array:
    """Ids of the ``k`` largest logits per row, without a full-vocab sort.

    The vocabulary is cut into blocks of ``_TOP_K_PREFILTER_BLOCK``; only the
    ``k`` blocks with the highest maxima can hold the top ``k`` (any other
    block's elements are beaten by ``k`` block maxima), so the final
    selection runs over ``k`` blocks plus the ragged tail of the vocabulary.
    Raw logits convert to float32 exactly, so ranking them is ranking the
    logprobs. Which of several exactly tied values fills the last slot is
    unspecified, as it was with a full-vocab ``argpartition``.
    """

    rows, vocab = logits.shape
    block = _TOP_K_PREFILTER_BLOCK
    full_blocks = vocab // block
    if k >= full_blocks:
        return _argpartition_top_k(logits, k)
    blocked = logits[:, : full_blocks * block].reshape(rows, full_blocks, block)
    block_ids = _argpartition_top_k(blocked.max(axis=-1), k)
    candidate_ids = (block_ids[..., None] * block + mx.arange(block)).reshape(
        rows, k * block
    )
    tail_ids = mx.broadcast_to(
        mx.arange(full_blocks * block, vocab), (rows, vocab - full_blocks * block)
    )
    candidate_ids = mx.concatenate([candidate_ids, tail_ids], axis=-1)
    candidates = mx.take_along_axis(logits, candidate_ids, axis=-1)
    chosen = _argpartition_top_k(candidates, k)
    return mx.take_along_axis(candidate_ids, chosen, axis=-1)


def _argpartition_top_k(values: mx.array, k: int) -> mx.array:
    return mx.argpartition(-values, kth=k - 1, axis=-1)[..., :k]


def _sorted_top_k(ids: np.ndarray, logprobs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each row by descending logprob; equal logprobs by ascending token id."""

    order = np.lexsort((ids, -logprobs), axis=-1)
    return (
        np.take_along_axis(ids, order, axis=-1),
        np.take_along_axis(logprobs, order, axis=-1),
    )


def _log_softmax_f32(logits: mx.array) -> mx.array:
    """Lazy float32 log-softmax over the last (vocabulary) axis."""
    logits = logits.astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def _top_k_logprobs(logprobs: mx.array, top_k: int) -> tuple[mx.array, mx.array]:
    """Lazy ``(ids, values)`` of the ``top_k`` largest entries per row.

    Unordered (argpartition); callers sort the k survivors on the host.
    """
    k = min(int(top_k), int(logprobs.shape[-1]))
    top_idx = mx.argpartition(-logprobs, kth=k - 1, axis=-1)[..., :k]
    return top_idx, mx.take_along_axis(logprobs, top_idx, axis=-1)


def first_token_logprobs(
    logits_row: mx.array,
    *,
    token_id: int,
    top_k: int,
) -> FirstTokenLogprobs:
    """Evaluate the raw distribution of one logits row for ``token_id``.

    ``logits_row`` must be the UNMASKED target row the token was sampled
    from. Everything is evaluated and copied to the host here, so later cache
    updates cannot alter the result. ``top_k`` 0 returns the sampled token's
    logprob with an empty ``top``.
    """
    logprobs = _log_softmax_f32(logits_row.reshape(-1))
    chosen = logprobs[int(token_id)]
    if int(top_k) <= 0:
        mx.eval(chosen)
        return FirstTokenLogprobs(int(token_id), float(chosen.item()), ())
    top_idx, top_vals = _top_k_logprobs(logprobs, top_k)
    mx.eval(chosen, top_idx, top_vals)
    pairs = sorted(
        zip(np.array(top_idx).tolist(), np.array(top_vals).tolist()),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return FirstTokenLogprobs(
        token_id=int(token_id),
        logprob=float(chosen.item()),
        top=tuple((int(token), float(value)) for token, value in pairs),
    )


PROMPT_SCORING_CHUNK_SIZE = 256


def _prompt_scoring_logit_chunks(
    rt: MTPLXRuntime,
    prompt_ids: list[int],
    *,
    chunk_size: int,
    abort_check: Callable[[], bool] | None = None,
):
    """Yield ``(start, end, logits)`` per prompt chunk for prompt scoring.

    The Gemma 4 assistant pair has no ``forward_ar``; its backend yields
    logits from its own chunked target prefill (see
    ``gemma4_prompt_scoring_logit_chunks``).
    """

    if getattr(rt, "backend_id", None) == "gemma4_assistant":
        from .backends.gemma4_assistant import gemma4_prompt_scoring_logit_chunks

        yield from gemma4_prompt_scoring_logit_chunks(
            rt, prompt_ids, chunk_size=chunk_size, abort_check=abort_check
        )
        return
    cache = _make_target_prefill_cache(rt)
    n = len(prompt_ids)
    prompt_array = mx.array([prompt_ids])
    for start in range(0, n, chunk_size):
        _check_postcommit_abort(abort_check)
        end = min(n, start + chunk_size)
        with attention_phase("prefill"):
            logits, _hidden = _forward_ar_optional_hidden(
                rt,
                prompt_array[:, start:end],
                cache=cache,
                hidden_variant=None,
                emit_logits=True,
            )
        yield start, end, logits
        # Drop this chunk before the next forward: one chunk resident.
        del logits


def score_prompt_logprobs(
    rt: MTPLXRuntime,
    prompt_ids: list[int],
    *,
    top_k: int,
    chunk_size: int = PROMPT_SCORING_CHUNK_SIZE,
    abort_check: Callable[[], bool] | None = None,
    prefill_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Teacher-forced prompt scoring: per-position next-token top-K logprobs.

    One prefill-shaped pass over the prompt, chunked so at most
    ``chunk_size x vocab`` logits are resident at once — the full-prompt
    logits tensor was the 32k memory-balloon root cause and must never come
    back. Position ``i`` of the result describes the model's distribution
    AFTER prefix ``prompt_ids[:i+1]`` (i.e. it predicts token ``i+1``): the
    standard echo+logprobs alignment that KL capture tools consume. Zero
    decode-hot-path cost: nothing here touches generation.
    """

    import numpy as np

    if not prompt_ids:
        raise ValueError("prompt_ids must not be empty")
    top_k = max(1, int(top_k))
    chunk_size = max(16, int(chunk_size))
    n = len(prompt_ids)
    token_logprobs: list[float | None] = []
    top_entries: list[list[tuple[int, float]]] = []
    started = time.perf_counter()
    for start, end, logits in _prompt_scoring_logit_chunks(
        rt, prompt_ids, chunk_size=chunk_size, abort_check=abort_check
    ):
        rows_logits = logits[0]
        row_lse = _row_logsumexp_f32(rows_logits)
        k = min(top_k, int(rows_logits.shape[-1]))
        top_idx = _exact_top_k_ids(rows_logits, k)
        top_vals = _logprobs_at(rows_logits, row_lse, top_idx)
        # Positions start..end-1 predict prompt tokens start+1..end; the
        # final prompt position has no target inside the prompt.
        target_rows = min(end, n - 1) - start
        if target_rows > 0:
            targets = mx.array(
                [prompt_ids[start + 1 : start + 1 + target_rows]]
            )[0][:, None]
            target_lp = _logprobs_at(
                rows_logits[:target_rows], row_lse[:target_rows], targets
            )[:, 0]
        else:
            target_lp = None
        if target_lp is not None:
            mx.eval(top_idx, top_vals, target_lp)
        else:
            mx.eval(top_idx, top_vals)
        idx_np, vals_np = _sorted_top_k(np.array(top_idx), np.array(top_vals))
        rows = end - start
        for row in range(rows):
            # The last prompt position's distribution predicts a token
            # outside the prompt; keep its top-K out of the echoed contract.
            if start + row >= n - 1:
                break
            top_entries.append(
                [
                    (int(idx_np[row, col]), float(vals_np[row, col]))
                    for col in range(idx_np.shape[1])
                ]
            )
        if target_lp is not None:
            token_logprobs.extend(float(v) for v in np.array(target_lp))
        del logits, rows_logits, row_lse, top_idx, top_vals
        if prefill_callback is not None:
            prefill_callback({"phase": "chunk", "tokens_done": end, "tokens_total": n})
    _check_postcommit_abort(abort_check)
    return {
        "positions": top_entries,
        "token_logprobs": token_logprobs,
        "prompt_tokens": n,
        "elapsed_s": time.perf_counter() - started,
    }


def _commit_ar_prompt_state(
    rt: MTPLXRuntime,
    prompt_ids: list[int],
    prompt_state: PromptState,
    *,
    session_bank: Any,
    session_id: str,
    template_hash: str | None,
    draft_head_identity: str | None,
    policy_fingerprint: str | None,
    vision_splice: Any | None = None,
) -> dict[str, object]:
    """Bank a plain-decoding prompt before its answer decodes, as generate_mtpk does.

    The next turn of a conversation shares this prompt and then differs where
    the answer starts (the client sends it back without its reasoning, or
    renders a tool call its own way). On a hybrid model it can only resume at
    a recurrent checkpoint, and the plain-decoding lane left none at the
    prompt's end: its prefill store skips suffixes under the store-on-prefill
    floor (1,024 tokens), so every follow-up resumed at the last turn that
    reached it and read up to that much again. The one-copy store banks a
    lease on the live cache plus a recurrent anchor at the prompt's end, so
    the answer decoding into the same buffers is never restored under this
    prefix; a copying store banks a snapshot, never a live reference to a
    cache the decode is about to change. Identity is what the lane's own
    lookup asks for: the trunk-only history and the contract's hidden variant.
    """

    started = time.perf_counter()
    snapshot_done = started
    try:
        boundaries = list(getattr(prompt_state, "gdn_boundaries", None) or [])
        committed_mtp_cache = prompt_state.committed_mtp_cache
        if one_copy_store(rt):
            bank_fields = prompt_lease_fields(
                prompt_state.trunk_cache,
                committed_mtp_cache=committed_mtp_cache,
                hidden=prompt_state.hidden,
                prompt_len=len(prompt_ids),
                boundaries=boundaries,
                runtime=rt,
                resumed_at=int(prompt_state.cached_tokens),
                lease_point=prompt_state.lease_point,
            )
        else:
            bank_fields = {
                "keep_live_ref": False,
                "mtp_history_snapshot": (
                    snapshot_cache(committed_mtp_cache)
                    if committed_mtp_cache is not None
                    else None
                ),
                "mtp_history_cache_ref": None,
                "gdn_boundaries": boundaries,
            }
        snapshot_done = time.perf_counter()
        put_timing: dict[str, object] = {}
        bank_ids = list(prompt_ids)
        if vision_splice is not None:
            from .vision.splice import vision_bank_key_ids

            bank_ids = vision_bank_key_ids(prompt_ids, vision_splice)
            if bank_ids is None:
                raise ValueError("An image prompt requires content-keyed cache IDs")
        entry = session_bank.put(
            runtime=rt,
            token_ids=bank_ids,
            cache=prompt_state.trunk_cache,
            logits=prompt_state.logits,
            hidden=prompt_state.hidden,
            hidden_variant=_resolve_runtime_base_hidden_variant(rt, None),
            session_id=session_id,
            template_hash=template_hash,
            mtp_history_policy=prompt_state.mtp_history_policy,
            draft_head_identity=draft_head_identity,
            policy_fingerprint=policy_fingerprint,
            snapshot_epoch=len(prompt_ids),
            mtp_snapshot_epoch=(
                len(prompt_ids) if committed_mtp_cache is not None else None
            ),
            timing_out=put_timing,
            **bank_fields,
        )
        put_done = time.perf_counter()
        return {
            "stored": entry is not None,
            "mode": "prompt_prefix",
            "reason": (
                "committed_prompt_prefix"
                if entry is not None
                else "sessionbank_snapshot_skipped"
            ),
            "prefix_len": int(entry.prefix_len if entry is not None else len(prompt_ids)),
            "nbytes": int(entry.nbytes if entry is not None else 0),
            "held_nbytes": int(entry.held_nbytes if entry is not None else 0),
            "elapsed_s": put_done - started,
            "mtp_snapshot_elapsed_s": snapshot_done - started,
            "put_elapsed_s": put_done - snapshot_done,
            "put_timing": put_timing,
            "cached_tokens": int(prompt_state.cached_tokens),
            "suffix_tokens": int(prompt_state.suffix_tokens),
        }
    except Exception as exc:
        # Like the prefill store beside it: a failed commit costs the next
        # turn its resume point, never this answer. The request log says why.
        return {
            "stored": False,
            "mode": "prompt_prefix",
            "reason": f"prompt_prefix_commit_error:{type(exc).__name__}",
            "elapsed_s": time.perf_counter() - started,
            "mtp_snapshot_elapsed_s": max(0.0, snapshot_done - started),
        }


@_with_prefill_context_tokens
@_with_inkling_attention_receipt
@_with_inkling_convolution_receipt
@counted_request
def generate_ar(
    rt: MTPLXRuntime,
    prompt_ids: list[int],
    *,
    max_tokens: int,
    sampler: SamplerConfig,
    seed: int = 0,
    stop_token_ids: set[int] | None = None,
    token_callback: Callable[[list[int]], None] | None = None,
    trace_label: str | None = None,
    trace_metadata: dict[str, Any] | None = None,
    prefill_callback: Callable[[dict[str, Any]], None] | None = None,
    repetition_stop: bool = False,
    loop_guard: bool = False,
    thinking_guard: ThinkingGuardConfig | None = None,
    constraint: Any | None = None,
    session_bank: Any | None = None,
    session_id: str | None = None,
    session_restore_mode: str = "clone",
    session_template_hash: str | None = None,
    session_draft_head_identity: str | None = None,
    session_policy_fingerprint: str | None = None,
    capture_final_state: bool = False,
    abort_check: Callable[[], bool] | None = None,
    first_token_logprobs_top_k: int | None = None,
    store_prefix_snapshot: bool | None = None,
    commit_prompt_state_to_bank: bool = False,
    vision_splice: Any | None = None,
    compute_mode: Any = None,
) -> GenerationOutput:
    from .engine.contracts import ComputeMode as _V3ComputeMode

    _resolved_compute_mode = _resolve_v3_compute_mode(rt, compute_mode)
    reject_non_k1_a3b_whole_moe_request(rt, entrypoint="generate_ar")
    if getattr(rt, "backend_id", None) == "gemma4_assistant":
        if constraint is not None:
            raise ValueError(
                "constrained decoding is not supported on the gemma4_assistant backend"
            )
        def _dispatch_gemma4_ar(*args: Any, vision_splice: Any | None = None, **kwargs: Any) -> GenerationOutput:
            from .backends.gemma4_assistant import generate_gemma4_ar

            if vision_splice is not None:
                kwargs["vision_splice"] = vision_splice
            return generate_gemma4_ar(*args, **kwargs)

        return _dispatch_gemma4_ar(
            rt,
            prompt_ids,
            max_tokens=max_tokens,
            sampler=sampler,
            seed=seed,
            stop_token_ids=stop_token_ids,
            token_callback=token_callback,
            trace_label=trace_label,
            trace_metadata=trace_metadata,
            prefill_callback=prefill_callback,
            repetition_stop=repetition_stop,
            session_bank=session_bank,
            session_restore_mode=session_restore_mode,
            session_template_hash=session_template_hash,
            session_draft_head_identity=session_draft_head_identity,
            session_policy_fingerprint=session_policy_fingerprint,
            capture_final_state=capture_final_state,
            first_token_logprobs_top_k=first_token_logprobs_top_k,
            abort_check=abort_check,
            vision_splice=vision_splice,
        )
    _v3_moe_stats, _v3_moe_base = _ensure_v3_moe_panel_fence(rt)
    _v3_dense_wiring_receipt = _ensure_v3_dense_wiring(rt, _resolved_compute_mode)
    _smode_session = (
        _SModeRequestSession(
            rt, _resolved_compute_mode, prompt_len=len(prompt_ids), max_tokens=max_tokens
        )
        if _resolved_compute_mode != _V3ComputeMode.LOSSLESS
        else None
    )
    counter_start = _runtime_counter_snapshot(rt)
    first_logprobs: FirstTokenLogprobs | None = None
    rng = np.random.default_rng(seed)
    # logit_bias / repetition_penalty / min_p, applied on every draw when a request sets them.
    ar_client_draw = ClientControlledDraw(sampler, prompt_ids) if client_controls(sampler) else None
    stop_token_ids = (
        _default_stop_tokens(rt.tokenizer) if stop_token_ids is None else stop_token_ids
    )
    started_all = time.perf_counter()
    ar_return_hidden = bool(
        rt.mtp_enabled
        and (
            _env_truthy("MTPLX_AR_RETURN_HIDDEN")
            or _env_truthy("MTPLX_DIAGNOSTIC_AR_RETURN_HIDDEN")
        )
    )
    # Warm prefix for the AR lane (#246): route through the same
    # restore-or-prefill machinery MTP uses. With no session bank this is
    # the cold prefill path; with one, warm turns restore the banked prefix
    # instead of unconditionally full-prefilling — and the reported
    # cached_tokens/cache_hit become real numbers instead of hardcoded
    # zeros, which also makes MTP-vs-AR benchmark comparisons honest.
    # mtp_history_policy="cycle" keeps AR requests on the trunk-only path
    # (no MTP history build), including on MTP-enabled runtimes serving
    # --generation-mode ar.
    _prompt_state_started = time.perf_counter()
    with (
        _smode_session.prefill_w4a8_scope()
        if _smode_session is not None
        else contextlib.nullcontext()
    ):
        prompt_state = restore_or_prefill_prompt_state(
            rt,
            prompt_ids,
            base_hidden_variant=None,
            mtp_history_policy="cycle",
            session_bank=session_bank,
            restore_mode=session_restore_mode,
            session_id=session_id,
            template_hash=session_template_hash,
            draft_head_identity=session_draft_head_identity,
            policy_fingerprint=session_policy_fingerprint,
            prefill_callback=prefill_callback,
            abort_check=abort_check,
            capture_hidden=ar_return_hidden,
            store_prefix_snapshot=store_prefix_snapshot,
            vision_splice=vision_splice,
        )
    if _smode_session is not None:
        _smode_session.maybe_convert_cache_to_tiered_rot_kv(prompt_state.trunk_cache)
        _smode_session.compress_gdn_states_dv(prompt_state.trunk_cache, stage="post_prefill")
    prompt_state_total_time_s = time.perf_counter() - _prompt_state_started
    # The prompt-prefix commit generate_mtpk makes, under the same conditions:
    # without it a follow-up whose history differs where this answer starts
    # resumes at an older checkpoint (_commit_ar_prompt_state).
    prompt_prefix_bank_commit: dict[str, object] = {}
    if (
        commit_prompt_state_to_bank
        and session_bank is not None
        and session_id is not None
        and prompt_ids
        and (
            int(prompt_state.suffix_tokens) > 0
            # An identical prompt took its conversation's only copy as a
            # lease: banked again before the answer decodes into it, so a
            # cancelled answer leaves the conversation where it was.
            or (
                one_copy_store(rt)
                and str(prompt_state.restore_mode).endswith("reference_lease")
            )
        )
    ):
        prompt_prefix_bank_commit = _commit_ar_prompt_state(
            rt,
            prompt_ids,
            prompt_state,
            session_bank=session_bank,
            session_id=session_id,
            template_hash=session_template_hash,
            draft_head_identity=session_draft_head_identity,
            policy_fingerprint=session_policy_fingerprint,
            vision_splice=vision_splice,
        )
    cache = prompt_state.trunk_cache
    logits = prompt_state.logits
    prompt_eval_time = prompt_state.prompt_eval_time_s
    tokens: list[int] = []
    events: list[dict] = []
    if constraint is not None:
        # The repetition trimmer retracts committed tokens, which would
        # desync the grammar matcher; constrained output is schema-shaped.
        repetition_stop = False
    repetition_config = _repetition_stop_config(bool(repetition_stop))
    repetition_long_cycle = _long_cycle_stop(repetition_config)
    repetition_result: RepetitionStopResult | None = None
    _loop_guard_config = loop_guard_config_from_env(
        bool(loop_guard), tokenizer=getattr(rt, "tokenizer", None)
    )
    _loop_guard = LoopGuard(_loop_guard_config) if _loop_guard_config.enabled else None
    _thinking_guard = (
        ThinkingGuard(thinking_guard)
        if thinking_guard is not None and thinking_guard.enabled
        else None
    )

    def _ar_steer_overlay(working: Sequence[int]) -> dict[int, float] | None:
        merged = (
            _loop_guard.penalties_for(working)
            if _loop_guard is not None and _loop_guard.armed
            else None
        )
        forced = (
            _thinking_guard.overlay_for(working)
            if _thinking_guard is not None and _thinking_guard.steering_active
            else None
        )
        if not forced:
            return merged
        if not merged:
            return forced
        combined = dict(merged)
        for token_id, value in forced.items():
            combined[token_id] = combined.get(token_id, 0.0) + value
        return combined

    target_decode_time = 0.0
    target_forward_graph_time = 0.0
    target_eval_time = 0.0
    verify_calls = 0
    trace = _DecodeTrace(
        prompt_tokens=len(prompt_ids),
        max_tokens=max_tokens,
        speculative_depth=0,
        sampler=sampler,
        verify_strategy="ar",
        verify_core="stock",
        mtp_history_policy="none",
        mtp_cache_policy="none",
        trace_label=trace_label,
        trace_metadata={**(trace_metadata or {}), "generation_mode": "ar"},
    )

    def trace_totals() -> dict[str, Any]:
        return {
            "generated_tokens": len(tokens),
            "accepted_drafts": 0,
            "rejected_drafts": 0,
            "drafted_tokens": 0,
            "verify_calls": verify_calls,
            "correction_tokens": 0,
            "bonus_tokens": 0,
            "verify_time_s": target_decode_time,
            "verify_forward_time_s": target_forward_graph_time,
            "verify_eval_time_s": target_eval_time,
            "verify_logits_eval_time_s": 0.0,
            "verify_hidden_eval_time_s": 0.0,
            "verify_joint_eval_time_s": target_eval_time,
            "verify_target_distribution_time_s": 0.0,
            "target_distribution_materialized_rows": 0,
            "target_distribution_materialized_windows": 0,
            "lazy_bonus_verify_calls": 0,
            "lazy_bonus_commit_time_s": 0.0,
            "verify_eval_unattributed_time_s": 0.0,
            "draft_time_s": 0.0,
            "accept_time_s": 0.0,
            "repair_time_s": 0.0,
            "commit_time_s": 0.0,
            "capture_commit_time_s": 0.0,
            "snapshot_time_s": 0.0,
            "bonus_time_s": 0.0,
            "verify_output_nbytes": 0,
            "draft_output_nbytes": 0,
            "mtp_history_append_nbytes": 0,
            "clear_cache_events": 0,
            "clear_cache_time_s": 0.0,
            "trunk_cache_materialize_events": 0,
            "trunk_cache_materialize_time_s": 0.0,
            "dirty_detach_events": 0,
            "dirty_detach_time_s": 0.0,
            "dirty_detach_arrays": 0,
            "dirty_detach_bytes": 0,
            "live_output_detach_events": 0,
            "live_output_detach_time_s": 0.0,
            "live_output_detach_arrays": 0,
            "live_output_detach_bytes": 0,
            "state_rebase_events": 0,
            "state_rebase_time_s": 0.0,
            "state_root_eval_events": 0,
            "state_root_eval_time_s": 0.0,
            "state_root_eval_arrays": 0,
            "trace_accounting_time_s": 0.0,
            "accepted_by_depth": [],
            "drafted_by_depth": [],
            "accept_probability_sum_by_depth": [],
        }

    def emit_trace(*, force: bool = False, final: bool = False) -> None:
        trace.maybe_emit(
            force=force,
            final=final,
            totals=trace_totals(),
            cache=cache,
            mtp_cache=None,
            mtp_history_materialize_every=0,
            mtp_history_materialize_events=0,
        )

    # F35 → 2.8.3: while the uncapped repetition stop is armed, the wire
    # must never outrun a future trim. The gate engages the holdback only
    # while the tail shows a forming loop (see _RepetitionStreamGate);
    # non-looping armed streams keep the live per-token wire. Disarmed
    # (all capped/benchmark requests): window is 0 and the historical
    # per-token callback pattern is byte-identical.
    _stream_gate = _RepetitionStreamGate(
        repetition_config,
        _repetition_stream_holdback_tokens(repetition_config)
        if token_callback is not None
        else 0,
    )
    _streamed_token_count = 0

    def emit_token(token: int) -> None:
        nonlocal _streamed_token_count
        if token_callback is not None:
            if _stream_gate.window <= 0:
                if not _is_stop(int(token), stop_token_ids):
                    token_callback([int(token)])
            else:
                limit = _stream_gate.emit_limit(tokens)
                if limit > _streamed_token_count:
                    released = [
                        int(t)
                        for t in tokens[_streamed_token_count:limit]
                        if not _is_stop(int(t), stop_token_ids)
                    ]
                    _streamed_token_count = limit
                    if released:
                        token_callback(released)
        emit_trace()

    # Double-buffered decode (mlx-lm pattern, PR #413-family contribution by
    # maceip in PR #396): dispatch step t+1's forward without blocking and let
    # the next sample's materialization be the only block point, so host
    # bookkeeping overlaps GPU execution. Ported DARK per the house
    # default-flip discipline: MTPLX_ASYNC_AR=1 arms the double-buffer; the
    # shipping default keeps the historical blocking eval, and audit runs
    # (MTPLX_EVAL_AUDIT) always stay synchronous.
    _ar_sync_eval = not (
        str(os.environ.get("MTPLX_ASYNC_AR", "")).strip().lower()
        in ("1", "true", "yes", "on")
    ) or bool(os.environ.get("MTPLX_EVAL_AUDIT"))

    for step in range(max_tokens):
        if _loop_guard is not None:
            _guard_transition = _loop_guard.observe(tokens)
            if _guard_transition is not None:
                events.append(
                    {
                        "step": step,
                        "loop_guard": {
                            "transition": _guard_transition,
                            "completion_tokens": len(tokens),
                            **_loop_guard.summary(),
                        },
                    }
                )
        if _thinking_guard is not None:
            _tg_transition = _thinking_guard.observe(tokens)
            if _tg_transition is not None:
                events.append(
                    {
                        "step": step,
                        "thinking_guard": {
                            "transition": _tg_transition,
                            "completion_tokens": len(tokens),
                            **_thinking_guard.summary(),
                        },
                    }
                )
        _steer_active = (
            (_loop_guard is not None and _loop_guard.armed)
            or (_thinking_guard is not None and _thinking_guard.steering_active)
        )
        logits_row = logits[0]
        if constraint is not None:
            # Masking precedes every shaping step in _sample_from_logits, so
            # both the greedy and sampled branches draw from the constrained
            # distribution (-inf survives temperature/top-p/penalties).
            logits_row = constraint.mask_logits_row(logits_row)
        if not _ar_sync_eval and step > 0:
            sync_started = time.perf_counter()
            _eval(logits_row)
            sync_elapsed = time.perf_counter() - sync_started
            target_eval_time += sync_elapsed
            target_decode_time += sync_elapsed
        ar_draw_kwargs = {
            "token_counts": Counter(tokens)
            if (sampler.presence_penalty or sampler.frequency_penalty)
            else None,
            "penalty_overlay": (_ar_steer_overlay(tokens) if _steer_active else None),
        }
        if ar_client_draw is not None:
            token = ar_client_draw.draw(logits_row, rng, **ar_draw_kwargs)
        else:
            token, _ = _sample_from_logits(logits_row, sampler, rng, **ar_draw_kwargs)
        if first_token_logprobs_top_k is not None and not tokens:
            first_logprobs = first_token_logprobs(
                logits[0], token_id=token, top_k=first_token_logprobs_top_k
            )
        tokens.append(token)
        emit_token(token)
        events.append({"step": step, "token": token})
        if constraint is not None:
            constraint.advance(token)
            if constraint.stopped and not _is_stop(token, stop_token_ids):
                # The grammar reached its terminal without the model emitting
                # a stop token; end here rather than decode past the document.
                events.append({"step": step, "constraint_stop": True})
                break
        repetition_result = _trim_repeated_suffix(
            tokens, repetition_config, repetition_long_cycle
        )
        if repetition_result is not None:
            events.append(
                {
                    "step": step,
                    "repetition_stop": {
                        "reason": repetition_result.reason,
                        "block_tokens": repetition_result.block_tokens,
                        "repeats": repetition_result.repeats,
                        "trimmed_tokens": repetition_result.repeated_tokens,
                    },
                }
            )
            break
        if step + 1 >= max_tokens or _is_stop(token, stop_token_ids):
            break

        started = time.perf_counter()
        profiler = _ar_forward_profiler(step)
        with (
            attention_phase("ar_decode"),
            _vision_rope_scope_for(vision_splice),
            _smode_session.tiered_rot_kv_attention_scope()
            if _smode_session is not None
            else contextlib.nullcontext(),
        ):
            if profiler is not None:
                profiler.enable()
            result_next = rt.forward_ar(
                mx.array([[token]]),
                cache=cache,
                return_hidden=ar_return_hidden,
            )
            if profiler is not None:
                profiler.disable()
        if ar_return_hidden:
            logits_next, hidden_next = result_next
        else:
            logits_next = result_next
            hidden_next = None
        forward_graph_elapsed = time.perf_counter() - started
        eval_started = time.perf_counter()
        if _ar_sync_eval:
            if hidden_next is None:
                _eval(logits_next)
            else:
                _eval(logits_next, hidden_next)
        else:
            if hidden_next is None:
                mx.async_eval(logits_next)
            else:
                mx.async_eval(logits_next, hidden_next)
            _owner_progress_tick()
        eval_elapsed = time.perf_counter() - eval_started
        elapsed_decode = time.perf_counter() - started
        target_decode_time += elapsed_decode
        target_forward_graph_time += forward_graph_elapsed
        target_eval_time += eval_elapsed
        verify_calls += 1
        logits = logits_next[:, -1, :]

    if token_callback is not None and _stream_gate.window > 0:
        # Armed-stream reconcile (F35): the trim decision is known here —
        # flush the held tail in full (no trim) or the post-trim remainder.
        _streamed_token_count = min(_streamed_token_count, len(tokens))
        _held_tail = [
            int(t)
            for t in tokens[_streamed_token_count:]
            if not _is_stop(int(t), stop_token_ids)
        ]
        _streamed_token_count = len(tokens)
        if _held_tail:
            token_callback(_held_tail)
    finish_reason = _finish_reason_from_tokens(
        tokens,
        stop_token_ids=stop_token_ids,
        max_tokens=max_tokens,
    )
    # Stamp elapsed before the final-state tail forward below: that pass is
    # session-bank bookkeeping done after the response is complete, and
    # billing it to AR would inflate every MTP-vs-AR comparison.
    elapsed = time.perf_counter() - started_all
    final_state: GenerationFinalState | None = None
    if capture_final_state and tokens and repetition_result is None:
        # The classic loop samples its final token and breaks before
        # forwarding it, so the cache is one token short of the committed
        # sequence and must be extended here.
        try:
            with (
                attention_phase("ar_decode"),
                _vision_rope_scope_for(vision_splice),
                _smode_session.tiered_rot_kv_attention_scope()
                if _smode_session is not None
                else contextlib.nullcontext(),
            ):
                tail_result = rt.forward_ar(
                    mx.array([[int(tokens[-1])]]),
                    cache=cache,
                    return_hidden=False,
                )
            tail_logits = (
                tail_result[0] if isinstance(tail_result, tuple) else tail_result
            )
            _eval(tail_logits)
            final_state = GenerationFinalState(
                final_trunk_cache=cache,
                final_logits=tail_logits[:, -1, :],
                final_hidden=None,
                final_committed_mtp_cache=None,
                generated_token_ids=tuple(int(token) for token in tokens),
                safe_to_commit=True,
                finish_reason=finish_reason,
                mtp_history_policy=prompt_state.mtp_history_policy,
                prompt_gdn_boundaries=tuple(prompt_state.gdn_boundaries or ()),
            )
        except Exception as exc:  # capture only — never lose a finished response
            final_state = None
            events.append({"final_state_capture_error": str(exc)})
            print(
                f"[mtplx] AR final-state capture failed ({exc}); response "
                "preserved, session-bank commit skipped for this turn",
                file=sys.stderr,
            )
    emit_trace(force=True, final=True)
    if _smode_session is not None:
        _smode_session.compress_gdn_states_dv(cache, stage="post_decode")
    stats = GenerationStats(
        mode="ar",
        generated_tokens=len(tokens),
        elapsed_s=elapsed,
        **_generation_rate_fields(
            generated_tokens=len(tokens),
            elapsed_s=elapsed,
            prompt_eval_time_s=prompt_eval_time,
            cache_restore_time_s=prompt_state.cache_restore_time_s,
            non_decode_extra_s=max(
                0.0,
                prompt_state_total_time_s
                - float(prompt_state.prompt_eval_time_s or 0.0)
                - float(prompt_state.cache_restore_time_s or 0.0),
            ),
        ),
        prompt_state_total_time_s=float(prompt_state_total_time_s),
        prompt_state_unattributed_time_s=float(
            max(
                0.0,
                prompt_state_total_time_s
                - float(prompt_state.prompt_eval_time_s or 0.0)
                - float(prompt_state.cache_restore_time_s or 0.0),
            )
        ),
        target_forward_time_s=prompt_eval_time + target_decode_time,
        prompt_eval_time_s=prompt_eval_time,
        prompt_tps=(
            prompt_state.suffix_tokens / prompt_eval_time
            if prompt_eval_time > 0
            else 0.0
        ),
        prompt_target_prefill_time_s=prompt_eval_time,
        prompt_target_prefill_tok_s=(
            prompt_state.suffix_tokens / prompt_eval_time
            if prompt_eval_time > 0
            else 0.0
        ),
        cache_restore_time_s=prompt_state.cache_restore_time_s,
        cached_tokens=prompt_state.cached_tokens,
        new_prefill_tokens=prompt_state.suffix_tokens,
        session_cache_hit=prompt_state.cache_hit,
        cache_source=prompt_state.cache_source,
        ssd_cache_hit=prompt_state.ssd_cache_hit,
        ssd_cached_tokens=prompt_state.ssd_cached_tokens,
        ssd_restore_s=prompt_state.ssd_restore_s,
        ssd_suffix_tokens=(
            prompt_state.suffix_tokens if prompt_state.ssd_cache_hit else 0
        ),
        cache_miss_reason=prompt_state.cache_miss_reason,
        session_restore_mode=prompt_state.restore_mode,
        session_prefill_store=dict(
            getattr(prompt_state, "prefill_store_snapshot", None) or {}
        ),
        session_prompt_prefix_bank_commit=prompt_prefix_bank_commit,
        session_restore_served=dict(
            getattr(prompt_state, "restore_served", None) or {}
        ),
        session_checkpoints=dict(
            getattr(prompt_state, "checkpoint_coverage", None) or {}
        ),
        prefill_forwards=dict(getattr(prompt_state, "prefill_forwards", None) or {}),
        verify_time_s=target_decode_time,
        verify_forward_time_s=target_forward_graph_time,
        verify_eval_time_s=target_eval_time,
        verify_joint_eval_time_s=target_eval_time,
        verify_calls=verify_calls,
        peak_memory_bytes=mx.get_peak_memory(),
        repetition_stop_triggered=repetition_result is not None,
        repetition_stop_reason=(
            repetition_result.reason if repetition_result is not None else None
        ),
        repetition_stop_block_tokens=(
            0 if repetition_result is None else repetition_result.block_tokens
        ),
        repetition_stop_repeats=(
            0 if repetition_result is None else repetition_result.repeats
        ),
        repetition_stop_trimmed_tokens=(
            0 if repetition_result is None else repetition_result.repeated_tokens
        ),
        repetition_stop_raw_tokens=(
            0
            if repetition_result is None
            else len(tokens) + repetition_result.repeated_tokens
        ),
        loop_guard=(_loop_guard.summary() if _loop_guard is not None else {}),
        thinking_guard=(
            _thinking_guard.summary() if _thinking_guard is not None else {}
        ),
        decode_trace_path=str(trace.path) if trace.path is not None else None,
        decode_trace_run_id=trace.run_id if trace.enabled else None,
        constraint_active=constraint is not None,
        constraint_completed=(constraint.completed if constraint is not None else None),
        constraint_masked_steps=(
            constraint.masked_steps if constraint is not None else 0
        ),
        constraint_mask_time_s=(
            constraint.mask_time_s if constraint is not None else 0.0
        ),
        compute_mode=_compute_mode_label(_resolved_compute_mode),
        v3_moe_panel=_v3_moe_panel_receipt(_v3_moe_stats, _v3_moe_base),
        v3_smode=(
            _smode_session.receipt()
            if _smode_session is not None
            else _lossless_smode_receipt()
        ),
        v3_runtime_receipt={
            "compute_mode": _compute_mode_label(_resolved_compute_mode),
            "v3_dense_wiring": _v3_dense_wiring_receipt,
        },
        events=events,
    )
    _attach_runtime_diagnostics(
        stats,
        rt,
        counter_start,
        ar_return_hidden=ar_return_hidden,
    )
    return GenerationOutput(
        tokens=tokens,
        text=_decode(rt.tokenizer, _strip_terminal_stop(tokens, stop_token_ids)),
        stats=stats,
        final_state=final_state,
        finish_reason=finish_reason,
        first_token_logprobs=first_logprobs,
    )


def generate_mtp1(
    rt: MTPLXRuntime,
    prompt_ids: list[int],
    *,
    max_tokens: int,
    sampler: SamplerConfig,
    seed: int = 0,
    stop_token_ids: set[int] | None = None,
    draft_sampler: SamplerConfig | None = None,
    verify_strategy: VerifyStrategy = "batched",
    verify_core: str = "stock",
    draft_margin_threshold: float | None = None,
    repetition_stop: bool = False,
) -> GenerationOutput:
    reject_non_k1_a3b_whole_moe_request(rt, entrypoint="generate_mtp1")
    if getattr(rt, "backend_id", None) == "inkling2_loop":
        # The strategy travels with the request: target_prefix keeps RC6's seeded tokens.
        return generate_mtpk(rt, prompt_ids, max_tokens=max_tokens, sampler=sampler,
                             speculative_depth=1, seed=seed, stop_token_ids=stop_token_ids,
                             draft_sampler=draft_sampler, repetition_stop=repetition_stop,
                             verify_strategy=verify_strategy)
    if not rt.mtp_enabled:
        raise RuntimeError("generate_mtp1 requires an MTP-enabled runtime")
    if verify_strategy not in {
        "batched",
        "sequential",
        "capture",
        "capture_commit",
        "graphbank",
        "graphbank_capture_commit",
    }:
        raise ValueError(
            "verify_strategy must be 'batched', 'sequential', 'capture', "
            "'capture_commit', 'graphbank', or 'graphbank_capture_commit'"
        )
    counter_start = _runtime_counter_snapshot(rt)
    verify_core_backend = resolve_gdn_capture_backend(verify_core)

    rng = np.random.default_rng(seed)
    draft_sampler = _effective_draft_sampler(sampler, draft_sampler)
    stop_token_ids = (
        _default_stop_tokens(rt.tokenizer) if stop_token_ids is None else stop_token_ids
    )
    started_all = time.perf_counter()
    cache, logits, hidden, target_time = _prefill(rt, prompt_ids, return_hidden=True)
    prompt_eval_time = target_time
    graphbank = (
        SpecDecodeGraphBank(rt, capture_backend=verify_core_backend)
        if verify_strategy in {"graphbank", "graphbank_capture_commit"}
        else None
    )
    tokens: list[int] = []
    events: list[dict] = []
    repetition_config = _repetition_stop_config(bool(repetition_stop))
    repetition_long_cycle = _long_cycle_stop(repetition_config)
    repetition_result: RepetitionStopResult | None = None
    accepted = rejected = drafted = 0
    skipped = 0
    draft_time = verify_time = 0.0
    verify_forward_time = 0.0
    verify_eval_time = 0.0
    snapshot_time = accept_time = rollback_time = repair_time = 0.0
    commit_time = capture_commit_time = 0.0
    bonus_time = 0.0
    bonus_tokens = correction_tokens = verify_calls = 0
    accept_probability_sum_by_depth = [0.0]
    deferred_correction_repairs = 0
    pending_primary: int | None = None

    step = 0
    while len(tokens) < max_tokens:
        repetition_result = _trim_repeated_suffix(
            tokens, repetition_config, repetition_long_cycle
        )
        if repetition_result is not None:
            events.append(
                {
                    "step": step,
                    "repetition_stop": {
                        "reason": repetition_result.reason,
                        "block_tokens": repetition_result.block_tokens,
                        "repeats": repetition_result.repeats,
                        "trimmed_tokens": repetition_result.repeated_tokens,
                    },
                }
            )
            break
        primary_already_emitted = pending_primary is not None
        if pending_primary is None:
            primary, _ = _sample_from_logits(logits[0], sampler, rng)
            tokens.append(primary)
        else:
            primary = pending_primary
            pending_primary = None
        event = {
            "step": step,
            "primary": primary,
            "accepted": None,
            "primary_already_emitted": primary_already_emitted,
            "verify_core": verify_core_backend.replace("_", "-"),
        }
        step += 1
        if len(tokens) >= max_tokens or _is_stop(primary, stop_token_ids):
            events.append(event)
            break

        started = time.perf_counter()
        draft_logits = rt.draft_mtp(
            hidden,
            mx.array([[primary]]),
            mtp_cache=rt.make_mtp_cache(),
        )
        draft_timed = False
        elapsed_draft = 0.0
        if draft_margin_threshold is not None or draft_sampler.temperature <= 0:
            _eval(draft_logits)
            elapsed_draft = time.perf_counter() - started
            draft_time += elapsed_draft
            draft_timed = True
        if draft_margin_threshold is not None:
            margin = _top2_margin(draft_logits[:, -1, :][0])
            event["top2_margin"] = margin
            if margin < draft_margin_threshold:
                _add_timing(event, "draft", elapsed_draft)
                skipped += 1
                event["accepted"] = None
                event["speculation_skipped"] = True
                event["verify_strategy"] = verify_strategy
                started = time.perf_counter()
                with attention_phase("decode_verify"):
                    logits_next, hidden_next = rt.forward_ar(
                        mx.array([[primary]]),
                        cache=cache,
                        return_hidden=True,
                    )
                _eval(logits_next, hidden_next)
                elapsed_commit = time.perf_counter() - started
                target_time += elapsed_commit
                commit_time += elapsed_commit
                _add_timing(event, "skip_forward", elapsed_commit)
                logits = logits_next[:, -1, :]
                hidden = hidden_next[:, -1:, :]
                events.append(event)
                continue
        draft_token, draft_q = _sample_draft_from_logits(
            draft_logits[:, -1, :][0],
            draft_sampler,
            rng,
            need_distribution=sampler.temperature > 0,
        )
        if not draft_timed:
            elapsed_draft = time.perf_counter() - started
            draft_time += elapsed_draft
            _add_timing(event, "draft", elapsed_draft)
        else:
            _add_timing(event, "draft", elapsed_draft)
        drafted += 1
        event["draft"] = draft_token

        if verify_strategy == "sequential":
            started = time.perf_counter()
            with (
                attention_phase("decode_verify"),
                row_stable_verify(sampler.temperature <= 0),
            ):
                verify_logits, verify_hidden = rt.forward_ar(
                    mx.array([[primary]]),
                    cache=cache,
                    return_hidden=True,
                )
            _eval(verify_logits, verify_hidden)
            elapsed_verify = time.perf_counter() - started
            verify_time += elapsed_verify
            target_time += elapsed_verify
            verify_calls += 1

            target_logits_for_draft = verify_logits[:, -1, :]
            started_accept = time.perf_counter()
            if sampler.temperature <= 0:
                target_token = int(
                    mx.argmax(target_logits_for_draft[0], axis=-1).item()
                )
                accepted_now = draft_token == target_token
                correction = target_token
                accept_probability = 1.0 if accepted_now else 0.0
            else:
                target_p = _distribution_from_mlx_logits(
                    target_logits_for_draft[0], sampler
                )
                if draft_q is None:
                    raise RuntimeError("non-greedy MTP requires a draft distribution")
                accept_prob = compute_acceptance_probability(
                    target_p,
                    draft_q,
                    draft_token,
                )
                accepted_now = float(rng.random()) <= accept_prob
                correction = (
                    draft_token
                    if accepted_now
                    else sample_from_distribution(
                        residual_distribution(target_p, draft_q), rng
                    )
                )
            elapsed_accept = time.perf_counter() - started_accept
            accept_time += elapsed_accept
            _add_timing(event, "accept", elapsed_accept)

            event["accepted"] = accepted_now
            event["accept_probability"] = float(
                accept_prob if sampler.temperature > 0 else accept_probability
            )
            event["correction"] = int(correction)
            event["verify_strategy"] = verify_strategy
            accept_probability_sum_by_depth[0] += float(event["accept_probability"])

            if accepted_now:
                accepted += 1
                tokens.append(draft_token)
                started = time.perf_counter()
                with attention_phase("decode_verify"):
                    logits_next, hidden_next = rt.forward_ar(
                        mx.array([[draft_token]]),
                        cache=cache,
                        return_hidden=True,
                    )
                _eval(logits_next, hidden_next)
                elapsed_commit = time.perf_counter() - started
                verify_time += elapsed_commit
                target_time += elapsed_commit
                commit_time += elapsed_commit
                _add_timing(event, "commit_forward", elapsed_commit)
                logits = logits_next[:, -1, :]
                hidden = hidden_next[:, -1:, :]
                if _is_stop(draft_token, stop_token_ids):
                    events.append(event)
                    break
            elif sampler.temperature <= 0:
                rejected += 1
                logits = verify_logits[:, -1, :]
                hidden = verify_hidden[:, -1:, :]
            else:
                rejected += 1
                correction_tokens += 1
                tokens.append(int(correction))
                started = time.perf_counter()
                with attention_phase("decode_verify"):
                    logits_next, hidden_next = rt.forward_ar(
                        mx.array([[int(correction)]]),
                        cache=cache,
                        return_hidden=True,
                    )
                _eval(logits_next, hidden_next)
                elapsed_repair = time.perf_counter() - started
                target_time += elapsed_repair
                repair_time += elapsed_repair
                _add_timing(event, "repair_forward", elapsed_repair)
                logits = logits_next[:, -1, :]
                hidden = hidden_next[:, -1:, :]
                if _is_stop(int(correction), stop_token_ids):
                    events.append(event)
                    break

            events.append(event)
            continue

        started = time.perf_counter()
        before_verify = snapshot_untrimmable_cache(cache)
        elapsed_snapshot = time.perf_counter() - started
        snapshot_time += elapsed_snapshot
        _add_timing(event, "snapshot", elapsed_snapshot)
        captures = None
        if verify_strategy in {"capture", "capture_commit", "graphbank_capture_commit"}:
            started = time.perf_counter()
            with (
                attention_phase("decode_verify"),
                row_stable_verify(sampler.temperature <= 0),
            ):
                if graphbank is not None:
                    verify_logits, verify_hidden, captures = (
                        graphbank.forward_ar_capture(
                            mx.array([[primary, draft_token]]),
                            cache=cache,
                            return_hidden=True,
                        )
                    )
                else:
                    verify_logits, verify_hidden, captures = rt.forward_ar_capture(
                        mx.array([[primary, draft_token]]),
                        cache=cache,
                        return_hidden=True,
                        capture_backend=verify_core_backend,
                    )
            _eval_verify_outputs(verify_logits, verify_hidden, captures)
            elapsed_verify = time.perf_counter() - started
            verify_time += elapsed_verify
            target_time += elapsed_verify
            verify_calls += 1
            if graphbank is not None:
                event["graphbank"] = graphbank.to_dict()

            target_logits_for_draft = verify_logits[:, 0, :]
            started_accept = time.perf_counter()
            if sampler.temperature <= 0:
                target_token = int(
                    mx.argmax(target_logits_for_draft[0], axis=-1).item()
                )
                accepted_now = draft_token == target_token
                correction = target_token
                accept_probability = 1.0 if accepted_now else 0.0
            else:
                target_p = _distribution_from_mlx_logits(
                    target_logits_for_draft[0], sampler
                )
                if draft_q is None:
                    raise RuntimeError("non-greedy MTP requires a draft distribution")
                accept_prob = compute_acceptance_probability(
                    target_p,
                    draft_q,
                    draft_token,
                )
                accepted_now = float(rng.random()) <= accept_prob
                correction = (
                    draft_token
                    if accepted_now
                    else sample_from_distribution(
                        residual_distribution(target_p, draft_q), rng
                    )
                )
            elapsed_accept = time.perf_counter() - started_accept
            accept_time += elapsed_accept
            _add_timing(event, "accept", elapsed_accept)

            event["accepted"] = accepted_now
            event["accept_probability"] = float(
                accept_prob if sampler.temperature > 0 else accept_probability
            )
            event["correction"] = int(correction)
            event["verify_strategy"] = verify_strategy
            accept_probability_sum_by_depth[0] += float(event["accept_probability"])

            if accepted_now:
                accepted += 1
                tokens.append(draft_token)
                logits = verify_logits[:, 1, :]
                hidden = verify_hidden[:, -1:, :]
                if _is_stop(draft_token, stop_token_ids):
                    events.append(event)
                    break
                if len(tokens) < max_tokens:
                    started_bonus = time.perf_counter()
                    bonus, _ = _sample_from_logits(logits[0], sampler, rng)
                    elapsed_bonus = time.perf_counter() - started_bonus
                    bonus_time += elapsed_bonus
                    _add_timing(event, "bonus_sample", elapsed_bonus)
                    tokens.append(bonus)
                    pending_primary = bonus
                    bonus_tokens += 1
                    event["bonus_token"] = int(bonus)
                    if _is_stop(bonus, stop_token_ids):
                        events.append(event)
                        break
            else:
                rejected += 1
                if sampler.temperature <= 0:
                    committed = False
                    if verify_strategy in {
                        "capture_commit",
                        "graphbank_capture_commit",
                    }:
                        from .gdn_capture import commit_captured_prefix

                        started_commit = time.perf_counter()
                        committed = commit_captured_prefix(
                            cache,
                            captures,
                            keep_tokens=1,
                            verified_tokens=2,
                        )
                        elapsed_commit = time.perf_counter() - started_commit
                        capture_commit_time += elapsed_commit
                        _add_timing(event, "capture_commit", elapsed_commit)
                    if committed:
                        logits = verify_logits[:, 0, :]
                        hidden = verify_hidden[:, 0:1, :]
                        event["capture_repair"] = "captured_primary_commit"
                    else:
                        started_rollback = time.perf_counter()
                        rollback_after_verify(cache, before_verify, verified_tokens=2)
                        elapsed_rollback = time.perf_counter() - started_rollback
                        rollback_time += elapsed_rollback
                        _add_timing(event, "rollback", elapsed_rollback)
                        started = time.perf_counter()
                        with (
                            attention_phase("decode_verify"),
                            row_stable_verify(sampler.temperature <= 0),
                        ):
                            logits_next, hidden_next = rt.forward_ar(
                                mx.array([[primary]]),
                                cache=cache,
                                return_hidden=True,
                            )
                        _eval(logits_next, hidden_next)
                        elapsed_repair = time.perf_counter() - started
                        target_time += elapsed_repair
                        repair_time += elapsed_repair
                        _add_timing(event, "repair_forward", elapsed_repair)
                        logits = logits_next[:, -1, :]
                        hidden = hidden_next[:, -1:, :]
                        event["capture_repair"] = "standard_primary_reforward"
                else:
                    correction_tokens += 1
                    tokens.append(int(correction))
                    committed = False
                    if verify_strategy in {
                        "capture_commit",
                        "graphbank_capture_commit",
                    }:
                        from .gdn_capture import commit_captured_prefix

                        started_commit = time.perf_counter()
                        committed = commit_captured_prefix(
                            cache,
                            captures,
                            keep_tokens=1,
                            verified_tokens=2,
                        )
                        elapsed_commit = time.perf_counter() - started_commit
                        capture_commit_time += elapsed_commit
                        _add_timing(event, "capture_commit", elapsed_commit)
                    if not committed:
                        started_rollback = time.perf_counter()
                        rollback_after_verify(cache, before_verify, verified_tokens=2)
                        elapsed_rollback = time.perf_counter() - started_rollback
                        rollback_time += elapsed_rollback
                        _add_timing(event, "rollback", elapsed_rollback)
                    if committed:
                        logits = verify_logits[:, 0, :]
                        hidden = verify_hidden[:, 0:1, :]
                        pending_primary = int(correction)
                        deferred_correction_repairs += 1
                        event["capture_repair"] = "captured_primary_pending_correction"
                        event["pending_primary"] = int(correction)
                    else:
                        started = time.perf_counter()
                        with (
                            attention_phase("decode_verify"),
                            row_stable_verify(sampler.temperature <= 0),
                        ):
                            logits_next, hidden_next = rt.forward_ar(
                                mx.array([[primary, int(correction)]]),
                                cache=cache,
                                return_hidden=True,
                            )
                        event["capture_repair"] = (
                            "standard_primary_correction_reforward"
                        )
                        _eval(logits_next, hidden_next)
                        elapsed_repair = time.perf_counter() - started
                        target_time += elapsed_repair
                        repair_time += elapsed_repair
                        _add_timing(event, "repair_forward", elapsed_repair)
                        logits = logits_next[:, -1, :]
                        hidden = hidden_next[:, -1:, :]
                    if _is_stop(int(correction), stop_token_ids):
                        events.append(event)
                        break

            events.append(event)
            continue

        started = time.perf_counter()
        with (
            attention_phase("decode_verify"),
            model_forward_kind("target_verify"),
            row_stable_verify(sampler.temperature <= 0),
        ):
            if graphbank is not None:
                verify_logits, verify_hidden = graphbank.forward_ar(
                    mx.array([[primary, draft_token]]),
                    cache=cache,
                    return_hidden=True,
                )
            else:
                verify_logits, verify_hidden = rt.forward_ar(
                    mx.array([[primary, draft_token]]),
                    cache=cache,
                    return_hidden=True,
                )
        if captures is not None:
            _eval_verify_outputs(verify_logits, verify_hidden, captures)
        else:
            _eval_verify_outputs(verify_logits, verify_hidden)
        elapsed_verify = time.perf_counter() - started
        verify_time += elapsed_verify
        target_time += elapsed_verify
        verify_calls += 1
        if graphbank is not None:
            event["graphbank"] = graphbank.to_dict()

        target_logits_for_draft = verify_logits[:, 0, :]
        started_accept = time.perf_counter()
        if sampler.temperature <= 0:
            target_token = int(mx.argmax(target_logits_for_draft[0], axis=-1).item())
            accepted_now = draft_token == target_token
            correction = target_token
            accept_probability = 1.0 if accepted_now else 0.0
        else:
            target_p = _distribution_from_mlx_logits(
                target_logits_for_draft[0], sampler
            )
            if draft_q is None:
                raise RuntimeError("non-greedy MTP requires a draft distribution")
            accept_prob = compute_acceptance_probability(
                target_p,
                draft_q,
                draft_token,
            )
            accepted_now = float(rng.random()) <= accept_prob
            correction = (
                draft_token
                if accepted_now
                else sample_from_distribution(
                    residual_distribution(target_p, draft_q), rng
                )
            )
        elapsed_accept = time.perf_counter() - started_accept
        accept_time += elapsed_accept
        _add_timing(event, "accept", elapsed_accept)

        event["accepted"] = accepted_now
        event["accept_probability"] = float(
            accept_prob if sampler.temperature > 0 else accept_probability
        )
        event["correction"] = int(correction)
        event["verify_strategy"] = verify_strategy
        accept_probability_sum_by_depth[0] += float(event["accept_probability"])

        if accepted_now:
            accepted += 1
            tokens.append(draft_token)
            logits = verify_logits[:, 1, :]
            hidden = verify_hidden[:, -1:, :]
            if _is_stop(draft_token, stop_token_ids):
                events.append(event)
                break
            if len(tokens) < max_tokens:
                started_bonus = time.perf_counter()
                bonus, _ = _sample_from_logits(logits[0], sampler, rng)
                elapsed_bonus = time.perf_counter() - started_bonus
                bonus_time += elapsed_bonus
                _add_timing(event, "bonus_sample", elapsed_bonus)
                tokens.append(bonus)
                pending_primary = bonus
                bonus_tokens += 1
                event["bonus_token"] = int(bonus)
                if _is_stop(bonus, stop_token_ids):
                    events.append(event)
                    break
        elif sampler.temperature <= 0:
            rejected += 1
            started_rollback = time.perf_counter()
            rollback_after_verify(cache, before_verify, verified_tokens=2)
            elapsed_rollback = time.perf_counter() - started_rollback
            rollback_time += elapsed_rollback
            _add_timing(event, "rollback", elapsed_rollback)
            started = time.perf_counter()
            with (
                attention_phase("decode_verify"),
                model_forward_kind("repair"),
                row_stable_verify(sampler.temperature <= 0),
            ):
                logits_next, hidden_next = rt.forward_ar(
                    mx.array([[primary]]),
                    cache=cache,
                    return_hidden=True,
                )
            _eval(logits_next, hidden_next)
            elapsed_repair = time.perf_counter() - started
            target_time += elapsed_repair
            repair_time += elapsed_repair
            _add_timing(event, "repair_forward", elapsed_repair)
            logits = logits_next[:, -1, :]
            hidden = hidden_next[:, -1:, :]
        else:
            rejected += 1
            correction_tokens += 1
            tokens.append(int(correction))
            started_rollback = time.perf_counter()
            rollback_after_verify(cache, before_verify, verified_tokens=2)
            elapsed_rollback = time.perf_counter() - started_rollback
            rollback_time += elapsed_rollback
            _add_timing(event, "rollback", elapsed_rollback)
            started = time.perf_counter()
            with attention_phase("decode_verify"):
                logits_next, hidden_next = rt.forward_ar(
                    mx.array([[primary, int(correction)]]),
                    cache=cache,
                    return_hidden=True,
                )
            _eval(logits_next, hidden_next)
            elapsed_repair = time.perf_counter() - started
            target_time += elapsed_repair
            repair_time += elapsed_repair
            _add_timing(event, "repair_forward", elapsed_repair)
            logits = logits_next[:, -1, :]
            hidden = hidden_next[:, -1:, :]
            if _is_stop(int(correction), stop_token_ids):
                events.append(event)
                break

        events.append(event)

    elapsed = time.perf_counter() - started_all
    reject_path_counts, repair_time_by_reject_depth = _reject_repair_breakdown(events)
    stats = GenerationStats(
        mode="mtp1",
        generated_tokens=len(tokens),
        elapsed_s=elapsed,
        **_generation_rate_fields(
            generated_tokens=len(tokens),
            elapsed_s=elapsed,
            prompt_eval_time_s=prompt_eval_time,
        ),
        accepted_drafts=accepted,
        rejected_drafts=rejected,
        drafted_tokens=drafted,
        skipped_drafts=skipped,
        verify_time_s=verify_time,
        verify_forward_time_s=verify_forward_time,
        verify_eval_time_s=verify_eval_time,
        draft_time_s=draft_time,
        target_forward_time_s=target_time,
        prompt_eval_time_s=prompt_eval_time,
        prompt_tps=(
            len(prompt_ids) / prompt_eval_time if prompt_eval_time > 0 else 0.0
        ),
        prompt_target_prefill_time_s=prompt_eval_time,
        prompt_target_prefill_tok_s=(
            len(prompt_ids) / prompt_eval_time if prompt_eval_time > 0 else 0.0
        ),
        snapshot_time_s=snapshot_time,
        accept_time_s=accept_time,
        rollback_time_s=rollback_time,
        repair_time_s=repair_time,
        commit_time_s=commit_time,
        capture_commit_time_s=capture_commit_time,
        bonus_time_s=bonus_time,
        peak_memory_bytes=mx.get_peak_memory(),
        bonus_tokens=bonus_tokens,
        correction_tokens=correction_tokens,
        verify_calls=verify_calls,
        accepted_by_depth=[accepted],
        drafted_by_depth=[drafted],
        accept_probability_sum_by_depth=accept_probability_sum_by_depth,
        mean_accept_probability_by_depth=_mean_accept_probability_by_depth(
            accept_probability_sum_by_depth,
            [drafted],
        ),
        graphbank=graphbank.to_dict() if graphbank is not None else {},
        reject_path_counts=reject_path_counts,
        repair_time_by_reject_depth_s=repair_time_by_reject_depth,
        deferred_correction_repairs=deferred_correction_repairs,
        repetition_stop_triggered=repetition_result is not None,
        repetition_stop_reason=(
            repetition_result.reason if repetition_result is not None else None
        ),
        repetition_stop_block_tokens=(
            0 if repetition_result is None else repetition_result.block_tokens
        ),
        repetition_stop_repeats=(
            0 if repetition_result is None else repetition_result.repeats
        ),
        repetition_stop_trimmed_tokens=(
            0 if repetition_result is None else repetition_result.repeated_tokens
        ),
        repetition_stop_raw_tokens=(
            0
            if repetition_result is None
            else len(tokens) + repetition_result.repeated_tokens
        ),
        events=events,
    )
    _attach_runtime_diagnostics(stats, rt, counter_start)
    finish_reason = (
        "stop"
        if repetition_result is not None
        else _finish_reason_from_tokens(
            tokens,
            stop_token_ids=stop_token_ids,
            max_tokens=max_tokens,
        )
    )
    return GenerationOutput(
        tokens=tokens,
        text=_decode(rt.tokenizer, _strip_terminal_stop(tokens, stop_token_ids)),
        stats=stats,
        finish_reason=finish_reason,
    )


_ACTIVE_SMODE_STACK: contextvars.ContextVar[contextlib.ExitStack | None] = contextvars.ContextVar(
    "_ACTIVE_SMODE_STACK", default=None
)


def _with_smode_request_cleanup(fn):
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        stack = contextlib.ExitStack()
        token = _ACTIVE_SMODE_STACK.set(stack)
        try:
            return fn(*args, **kwargs)
        finally:
            try:
                stack.close()
            finally:
                _ACTIVE_SMODE_STACK.reset(token)

    return wrapper


@_with_prefill_context_tokens
@_with_smode_request_cleanup
@_with_dense_mrope_request
@_with_inkling_attention_receipt
@_with_inkling_convolution_receipt
@counted_request
def generate_mtpk(
    rt: MTPLXRuntime,
    prompt_ids: list[int],
    *,
    abort_check: Callable[[], bool] | None = None,
    max_tokens: int,
    sampler: SamplerConfig,
    speculative_depth: int,
    seed: int = 0,
    stop_token_ids: set[int] | None = None,
    base_hidden_variant: str | None = None,
    mtp_hidden_variant: str | None = None,
    mtp_cache_policy: str = "persistent",
    mtp_history_policy: str = "cycle",
    draft_sampler: SamplerConfig | None = None,
    draft_margin_threshold: float | None = None,
    min_speculative_depth: int = 1,
    verify_strategy: VerifyStrategy | None = None,
    verify_core: str = "stock",
    draft_core: str = "stock",
    mtp_corrector: Any | None = None,
    adaptive_policy: AdaptiveDepthPolicy | ExpectedValueDepthPolicy | None = None,
    online_hidden_corrector_alpha: float = 0.0,
    online_hidden_corrector_decay: float = 0.8,
    online_hidden_corrector_warmup: int = 1,
    online_hidden_corrector_max_feed_depth: int | None = None,
    online_hidden_corrector_key: str = "global",
    online_correction_cache: bool = False,
    online_correction_cache_min_depth: int = 1,
    online_correction_cache_key: str = "local_prefix",
    prompt_correction_cache: bool = False,
    prompt_correction_cache_min_depth: int = 2,
    adapter_ensemble_q: bool = False,
    adapter_ensemble_epsilon: float = 0.5,
    adapter_ensemble_min_depth: int = 2,
    mtp_topk_reranker: Any | None = None,
    token_callback: Callable[[list[int]], None] | None = None,
    session_bank: Any | None = None,
    session_id: str | None = None,
    session_restore_mode: str = "clone",
    session_template_hash: str | None = None,
    session_draft_head_identity: str | None = None,
    session_policy_fingerprint: str | None = None,
    capture_final_state: bool = False,
    commit_prompt_state_to_bank: bool = False,
    commit_prompt_state_keep_live_ref: bool = False,
    trace_label: str | None = None,
    trace_metadata: dict[str, Any] | None = None,
    prefill_callback: Callable[[dict[str, Any]], None] | None = None,
    repetition_stop: bool = False,
    loop_guard: bool = False,
    thinking_guard: ThinkingGuardConfig | None = None,
    vision_splice: Any | None = None,
    constraint: Any | None = None,
    adaptive_width_policy: Any | None = None,
    first_token_logprobs_top_k: int | None = None,
    store_prefix_snapshot: bool | None = None,
    compute_mode: Any = None,
) -> GenerationOutput:
    """Generate with a fixed native-MTP depth.

    ``store_prefix_snapshot`` is this request's store-on-prefill decision
    (``restore_or_prefill_prompt_state``): None follows the
    MTPLX_SESSION_STORE_ON_PREFILL kill switch, False skips the prompt
    snapshot for this request only (the server's admission does this when
    the snapshot's copy is what would cross the memory line).

    The implementation is deliberately conservative: every reject restores the
    target cache snapshot and re-forwards only the committed prefix. This keeps
    the hybrid GDN/attention cache contract exact while we measure depth.
    """
    from .engine.contracts import ComputeMode as _V3ComputeMode

    _resolved_compute_mode = _resolve_v3_compute_mode(rt, compute_mode)
    if getattr(rt, "backend_id", None) == "gemma4_assistant":
        def _dispatch_gemma4_assistant(*args: Any, vision_splice: Any | None = None, **kwargs: Any) -> GenerationOutput:
            from .backends.gemma4_assistant import generate_gemma4_assistant

            if vision_splice is not None:
                kwargs["vision_splice"] = vision_splice
            return generate_gemma4_assistant(*args, **kwargs)

        runtime_block_size = int(getattr(getattr(rt, "config", None), "draft_block_size", 0) or 0)
        requested_block_size = int(speculative_depth or 0)
        effective_block_size = (
            runtime_block_size
            if requested_block_size in {0, 3} and runtime_block_size > 0
            else requested_block_size
        )
        return _dispatch_gemma4_assistant(
            rt,
            prompt_ids,
            max_tokens=max_tokens,
            sampler=sampler,
            draft_sampler=draft_sampler,
            speculative_depth=effective_block_size,
            seed=seed,
            stop_token_ids=stop_token_ids,
            token_callback=token_callback,
            session_bank=session_bank,
            session_restore_mode=session_restore_mode,
            session_template_hash=session_template_hash,
            session_draft_head_identity=session_draft_head_identity,
            session_policy_fingerprint=session_policy_fingerprint,
            capture_final_state=capture_final_state,
            trace_label=trace_label,
            trace_metadata=trace_metadata,
            prefill_callback=prefill_callback,
            repetition_stop=repetition_stop,
            requested_speculative_depth=requested_block_size,
            first_token_logprobs_top_k=first_token_logprobs_top_k,
            abort_check=abort_check,
            vision_splice=vision_splice,
        )

    if not rt.mtp_enabled:
        raise RuntimeError("generate_mtpk requires an MTP-enabled runtime")
    if getattr(rt, "backend_id", None) == "inkling2_loop":
        from .models.inkling.generation import generate

        _inkling_kwargs: dict[str, Any] = dict(
            max_tokens=max_tokens, sampler=sampler, depth=speculative_depth,
            draft_sampler=draft_sampler, repetition_stop=repetition_stop,
            seed=seed, stop_token_ids=stop_token_ids, token_callback=token_callback,
            prefill_callback=prefill_callback, session_bank=session_bank, session_id=session_id,
            session_restore_mode=session_restore_mode, session_template_hash=session_template_hash,
            session_draft_head_identity=session_draft_head_identity,
            session_policy_fingerprint=session_policy_fingerprint, capture_final_state=capture_final_state,
            commit_prompt_state_to_bank=commit_prompt_state_to_bank, vision_splice=vision_splice,
            constraint=constraint, abort_check=abort_check, first_token_logprobs_top_k=first_token_logprobs_top_k,
            store_prefix_snapshot=store_prefix_snapshot, verify_strategy=verify_strategy,
            thinking_guard=thinking_guard,
        )
        if bool((trace_metadata or {}).get("warmup")):
            _inkling_kwargs["warmup"] = True
        return generate(rt, prompt_ids, **_inkling_kwargs)
    _v3_moe_stats, _v3_moe_base = _ensure_v3_moe_panel_fence(rt)
    _v3_dense_wiring_receipt = _ensure_v3_dense_wiring(rt, _resolved_compute_mode)
    _smode_session = (
        _SModeRequestSession(
            rt, _resolved_compute_mode, prompt_len=len(prompt_ids), max_tokens=max_tokens
        )
        if _resolved_compute_mode != _V3ComputeMode.LOSSLESS
        else None
    )
    # FR-Spec legacy lane (2026-08-25): when the pruned draft head is swapped
    # in globally (MTPLX_FRSPEC_LEGACY), sampled draft ids are LOCAL rows of
    # the shortlist. They are remapped to full-vocab ids at the single draft
    # convergence point below, width-guarded on the logits row so an
    # unswapped graph degrades to exact full-vocab drafting, never a mismap.
    _frspec_legacy_ids, _frspec_legacy_full = _installed_proposal_vocabulary(rt.model)
    from .engine import sites_qwen35
    routed_verify = sites_qwen35.serves(rt)
    if verify_strategy is None:
        verify_strategy = "capture_commit" if routed_verify else "batched"
    _compiled_verify_mode = compiled_verify_mode(rt if adaptive_width_policy is None else None)
    if routed_verify and "MTPLX_COMPILED_VERIFY" not in os.environ:
        _compiled_verify_mode = "on"
    base_hidden_variant = _resolve_runtime_base_hidden_variant(rt, base_hidden_variant)
    mtp_hidden_variant = _resolve_runtime_mtp_hidden_variant(rt, mtp_hidden_variant)
    requested_speculative_depth = int(speculative_depth)
    if requested_speculative_depth < 1:
        raise ValueError("speculative_depth must be >= 1")
    if min_speculative_depth < 0:
        raise ValueError("min_speculative_depth must be >= 0")
    if min_speculative_depth > requested_speculative_depth:
        raise ValueError("min_speculative_depth cannot exceed speculative_depth")
    speculative_depth, long_context_depth_policy = resolve_long_context_mtp_depth(
        prompt_tokens=len(prompt_ids),
        requested_depth=requested_speculative_depth,
        min_depth=min_speculative_depth,
    )
    if min_speculative_depth > speculative_depth:
        raise ValueError("min_speculative_depth cannot exceed speculative_depth")
    if mtp_cache_policy not in {"persistent", "fresh"}:
        raise ValueError("mtp_cache_policy must be 'persistent' or 'fresh'")
    mtp_history_policy = _normalize_mtp_history_policy(mtp_history_policy)
    if online_hidden_corrector_alpha < 0:
        raise ValueError("online_hidden_corrector_alpha must be >= 0")
    if not 0 <= online_hidden_corrector_decay < 1:
        raise ValueError("online_hidden_corrector_decay must be in [0, 1)")
    if online_hidden_corrector_warmup < 0:
        raise ValueError("online_hidden_corrector_warmup must be >= 0")
    if (
        online_hidden_corrector_max_feed_depth is not None
        and online_hidden_corrector_max_feed_depth < 1
    ):
        raise ValueError("online_hidden_corrector_max_feed_depth must be >= 1")
    if online_hidden_corrector_key not in {"global", "token"}:
        raise ValueError("online_hidden_corrector_key must be 'global' or 'token'")
    if online_correction_cache_min_depth < 1:
        raise ValueError("online_correction_cache_min_depth must be >= 1")
    if prompt_correction_cache_min_depth < 1:
        raise ValueError("prompt_correction_cache_min_depth must be >= 1")
    if online_correction_cache_key not in {
        "local_prefix",
        "source_token",
        "primary_source",
    }:
        raise ValueError(
            "online_correction_cache_key must be 'local_prefix', "
            "'source_token', or 'primary_source'"
        )
    if draft_core not in {"stock", "device-d2", "device"}:
        raise ValueError("draft_core must be 'stock', 'device-d2', or 'device'")
    # Dense-path image request roped at grid positions (None otherwise, text
    # requests included). The compiled routes carry the request's rotary
    # delta on their tensor-offset caches (mtplx.rope_origin), so an admitted
    # request takes the compiled verifier, the graph bank and its compiled
    # draft core like a text request; the admission names what stays eager.
    _dense_mrope_request = _dense_mrope_state_of(vision_splice)
    _dense_text_model = getattr(rt.model, "language_model", rt.model)
    _dense_model_type = getattr(
        getattr(_dense_text_model, "args", None), "model_type", None
    )
    _dense_admission = _dense_vision_compiled_verify_admission(
        vision_splice,
        prompt_ids,
        dense_model=(
            _dense_mrope_request is not None
            or _dense_mrope_capable(rt)
            or _dense_model_type in {"qwen3_5", "qwen3_5_text", "prism_hadamard_qwen35"}
        ),
    )
    _dense_admitted = _dense_admission["refusal"] is None
    if _dense_mrope_request is not None and draft_core != "stock" and not _dense_admitted:
        # A refused request keeps today's routes end to end: the eager
        # verifier and the stock draft core, each counted once.
        _note_demotion("vision_request_eager_draft", _DENSE_MROPE_DRAFT_REFUSED_REASON)
        _dense_admission["draft_core_forced"] = _DENSE_MROPE_DRAFT_REFUSED_REASON
        draft_core = "stock"
    if not 0.0 <= adapter_ensemble_epsilon <= 1.0:
        raise ValueError("adapter_ensemble_epsilon must be in [0, 1]")
    if adapter_ensemble_min_depth < 1:
        raise ValueError("adapter_ensemble_min_depth must be >= 1")
    if verify_strategy not in {
        "batched",
        "capture_commit",
        "graphbank",
        "graphbank_capture_commit",
        "target_prefix",
        "trim_commit",
    }:
        raise ValueError(
            "verify_strategy must be 'batched', 'capture_commit', "
            "'graphbank', 'graphbank_capture_commit', 'target_prefix', "
            "or 'trim_commit'"
        )
    target_prefix_verify = verify_strategy == "target_prefix"
    # Constrained requests never engage the exact A3B route: the route
    # pre-commits its rejection correction (no None-guard on the append),
    # while the #186 phase-3 grammar clamp expects a grammar-illegal
    # correction to be dropped so the next masked primary resamples it.
    # The stock target_prefix lane below carries that contract.
    #
    # Context-copy on this lane is a DRAFT SOURCE (a prompt match feeds the
    # depth-1 draft; see context_copy_target_prefix_enabled), which conflicts
    # with the compiled K1 route's device-draft (R1) contract.  So the
    # compiled route stays STRICTLY K1/device-drafted: when the opt-in flag
    # takes over the lane, the route steps aside (exactly like the constraint
    # case) and the whole request runs the non-compiled target_prefix lane,
    # whose 2-row verify cycles are byte-exact to AR for any draft source.
    # The two improvement families never share a cycle: the compiled route
    # wins on pure-K1 requests, prompt-lookup drafting wins on the
    # non-compiled lane.  Keyed on the FLAG (not on whether streaks fire) so
    # ccopy-off on this lane is a clean byte-exactness baseline.  Whole-MoE
    # (needs the compiled route) and penalties (disable ccopy) both keep the
    # compiled route -- mirrors the ccopy_active gate below.
    from .context_copy import (
        context_copy_target_prefix_enabled as _cc_tp_enabled_early,
    )
    _penalty_bearing_request = bool(sampler.presence_penalty) or bool(
        sampler.frequency_penalty
    )
    _ccopy_takes_over_lane = (
        target_prefix_verify
        and _cc_tp_enabled_early()
        and not _penalty_bearing_request
        and not bool(getattr(rt, "a3b_whole_moe_installed", False))
    )
    # Penalties are host-side sampler state (running token counts) that neither
    # the ccopy takeover nor the compiled device-draft contract carries. Steer
    # penalty-bearing requests to the eager host lane up front: letting them
    # fall onto the compiled route hard-fails its sampler validator (solo
    # requests 500'd on the composite daemon while penalty cohorts already took
    # the batch scheduler's dense host fallback).
    # An image request roped at its grid positions (mtplx.dense_mrope) stays
    # off the A3B route: its fixed caches carry no rotary delta, so its rows
    # after the prompt would rotate at the plain index. It takes the generic
    # route, whose caches the admission below hands the delta.
    exact_a3b_target_prefix_factory = (
        rt.a3b_compiled_target_prefix_factory
        if target_prefix_verify and constraint is None
        and not _ccopy_takes_over_lane
        and not _penalty_bearing_request
        and _dense_mrope_request is None
        else None
    )
    exact_a3b_target_prefix = exact_a3b_target_prefix_factory is not None
    a3b_route_declined = _a3b_route_decline_reason(
        rt,
        target_prefix_verify=bool(target_prefix_verify),
        constrained=constraint is not None,
        context_copy_takeover=bool(_ccopy_takes_over_lane),
        penalties=bool(_penalty_bearing_request),
        image_grid_positions=_dense_mrope_request is not None,
    )
    draft_sampler = _effective_draft_sampler(sampler, draft_sampler)
    draft_replay.begin(prompt_ids, sampler=sampler, draft_sampler=draft_sampler, depth=speculative_depth)
    _loop_guard_config = loop_guard_config_from_env(
        bool(loop_guard), tokenizer=getattr(rt, "tokenizer", None)
    )
    if adaptive_width_policy is not None:
        if adaptive_policy is not None:
            raise ValueError(
                "adaptive width policy cannot be combined with another adaptive policy"
            )
        if draft_margin_threshold is not None:
            raise ValueError(
                "adaptive width policy cannot be combined with draft_margin_threshold"
            )
        incompatible_features = {
            "draft_core": draft_core != "stock",
            "mtp_corrector": mtp_corrector is not None,
            "online_hidden_corrector": online_hidden_corrector_alpha != 0.0,
            "online_correction_cache": online_correction_cache,
            "prompt_correction_cache": prompt_correction_cache,
            "adapter_ensemble_q": adapter_ensemble_q,
            "mtp_topk_reranker": mtp_topk_reranker is not None,
            "session_bank": session_bank is not None,
            "vision_splice": vision_splice is not None,
            "constraint": constraint is not None,
            "loop_guard": _loop_guard_config.enabled,
            "thinking_guard": thinking_guard is not None,
            "compiled_verify": _compiled_verify_mode != "off",
        }
        selected_features = [
            name for name, selected in incompatible_features.items() if selected
        ]
        if selected_features:
            raise ValueError(
                "adaptive width policy requires its fixed canonical lane; "
                f"incompatible features: {selected_features}"
            )
        validate_installed_deepseek_v4_adaptive_width_policy(
            adaptive_width_policy,
            rt,
            sampler=sampler,
            draft_sampler=draft_sampler,
            speculative_depth=speculative_depth,
            verify_strategy=verify_strategy,
            verify_core=verify_core,
            mtp_history_policy=mtp_history_policy,
        )
    if bool(getattr(rt, "a3b_whole_moe_installed", False)):
        whole_moe_prefill_layout = _sustained_prefill_layout()
        validate_a3b_whole_moe_request(
            verify_strategy=verify_strategy,
            requested_speculative_depth=requested_speculative_depth,
            speculative_depth=speculative_depth,
            verify_core=verify_core,
            draft_core=draft_core,
            compiled_target_prefix=exact_a3b_target_prefix,
            session_bank_present=session_bank is not None,
            vision_splice_present=vision_splice is not None,
            prefill_layout=whole_moe_prefill_layout,
        )
        ensure_a3b_whole_moe_request_preflight(
            rt,
            prompt_ids,
            max_tokens=max_tokens,
            base_hidden_variant=base_hidden_variant,
            prefill_layout=whole_moe_prefill_layout,
        )
    if target_prefix_verify:
        if exact_a3b_target_prefix:
            validate_a3b_k1_target_prefix_sampler(sampler)
            validate_a3b_k1_device_draft_request(
                draft_sampler,
                draft_margin_threshold=draft_margin_threshold,
                adaptive_policy=adaptive_policy,
                draft_core=draft_core,
                online_correction_cache=online_correction_cache,
                prompt_correction_cache=prompt_correction_cache,
                adapter_ensemble_q=adapter_ensemble_q,
                mtp_topk_reranker=mtp_topk_reranker,
                loop_guard=_loop_guard_config.enabled,
                presence_penalty=float(sampler.presence_penalty),
                frequency_penalty=float(sampler.frequency_penalty),
            )
        else:
            _validate_target_prefix_sampler_request(sampler)
    counter_start = _runtime_counter_snapshot(rt)
    first_logprobs: FirstTokenLogprobs | None = None
    verify_core_backend = resolve_gdn_capture_backend(verify_core)
    online_hidden_enabled = online_hidden_corrector_alpha > 0.0
    online_hidden_max_feed_depth = (
        max(0, speculative_depth - 1)
        if online_hidden_corrector_max_feed_depth is None
        else int(online_hidden_corrector_max_feed_depth)
    )

    rng = np.random.default_rng(seed)

    def _default_cycle_draft_reader(
        draft_logits: mx.array,
        *,
        depth_index: int,
        need_distribution: bool,
        decision_margins: list[float],
    ) -> tuple[int, np.ndarray | SparseDistribution | None, bool]:
        del depth_index, decision_margins
        return _fixed_width_draft_reader(
            draft_logits,
            draft_sampler,
            rng,
            need_distribution=need_distribution,
        )

    def _relaxed_tie_cycle_draft_reader(
        draft_logits: mx.array,
        *,
        depth_index: int,
        need_distribution: bool,
        decision_margins: list[float],
    ) -> tuple[int, np.ndarray | SparseDistribution | None, bool]:
        del depth_index, need_distribution, decision_margins
        distribution = sparse_distribution_from_mlx_logits_relaxed_ties(
            draft_logits[:, -1, :][0], draft_sampler
        )
        if distribution is None:
            raise RuntimeError("relaxed-tie draft sampler requires temperature and top-k")
        return sample_from_distribution(distribution, rng), distribution, False

    if adaptive_width_policy is None:
        installed_cycle_draft_reader = (
            _relaxed_tie_cycle_draft_reader
            if bool(getattr(rt, "qwen4_relaxed_draft_ties", False))
            and draft_sampler.temperature > 0
            and int(draft_sampler.top_k) > 0
            else _default_cycle_draft_reader
        )
        adaptive_width_cycle_readers = (installed_cycle_draft_reader,) * max(
            1, int(speculative_depth)
        )
        capture_forward_routes = (rt.forward_ar_capture,) * max(
            1, int(speculative_depth)
        )

        def record_adaptive_width_event(
            event: dict[str, Any],
            *,
            cycle_depth: int,
            decision_margins: list[float],
            selected_draft_depth: int,
        ) -> None:
            del event, cycle_depth, decision_margins, selected_draft_depth

    else:
        adaptive_width_margin_stops = (
            adaptive_width_policy.stop_after_d1,
            adaptive_width_policy.stop_after_d2,
        )
        adaptive_width_d1_threshold = float(
            adaptive_width_policy.d1_margin_threshold
        )
        adaptive_width_d2_threshold = float(
            adaptive_width_policy.d2_margin_threshold
        )
        adaptive_width_max_depth = int(adaptive_width_policy.max_speculative_depth)
        capture_forward_routes = adaptive_width_policy.target_routes

        def adaptive_tail_k1_reader(
            draft_logits: mx.array,
            *,
            depth_index: int,
            need_distribution: bool,
            decision_margins: list[float],
        ) -> tuple[int, np.ndarray | SparseDistribution | None, bool]:
            del depth_index, decision_margins
            return _adaptive_tail_k1_draft_reader(
                draft_logits,
                draft_sampler,
                rng,
                need_distribution=need_distribution,
            )

        def adaptive_tail_k2_reader(
            draft_logits: mx.array,
            *,
            depth_index: int,
            need_distribution: bool,
            decision_margins: list[float],
        ) -> tuple[int, np.ndarray | SparseDistribution | None, bool]:
            del depth_index, decision_margins
            return _adaptive_tail_k2_draft_reader(
                draft_logits,
                draft_sampler,
                rng,
                need_distribution=need_distribution,
            )

        def adaptive_full_k3_reader(
            draft_logits: mx.array,
            *,
            depth_index: int,
            need_distribution: bool,
            decision_margins: list[float],
        ) -> tuple[int, np.ndarray | SparseDistribution | None, bool]:
            return _adaptive_full_k3_draft_reader(
                draft_logits,
                draft_sampler,
                rng,
                depth_index=depth_index,
                need_distribution=need_distribution,
                decision_margins=decision_margins,
                margin_stops=adaptive_width_margin_stops,
            )

        adaptive_width_cycle_readers = (
            adaptive_tail_k1_reader,
            adaptive_tail_k2_reader,
            adaptive_full_k3_reader,
        )

        def record_adaptive_width_event(
            event: dict[str, Any],
            *,
            cycle_depth: int,
            decision_margins: list[float],
            selected_draft_depth: int,
        ) -> None:
            event["adaptive_width_policy"] = {
                "kind": "deepseek_v4_preregistered_max_k3",
                "eligible_full_k3": cycle_depth == adaptive_width_max_depth,
                "d1_margin_threshold": adaptive_width_d1_threshold,
                "d2_margin_threshold": adaptive_width_d2_threshold,
                "decision_margins": list(decision_margins),
                "selected_draft_depth": selected_draft_depth,
                "target_rows": selected_draft_depth + 1,
            }

    if mtp_corrector is not None:
        corrector_variant = getattr(mtp_corrector, "hidden_variant", mtp_hidden_variant)
        if corrector_variant != mtp_hidden_variant:
            raise ValueError(
                f"MTP corrector expects hidden variant {corrector_variant!r}, "
                f"but mtp_hidden_variant is {mtp_hidden_variant!r}"
            )
    stop_token_ids = (
        _default_stop_tokens(rt.tokenizer) if stop_token_ids is None else stop_token_ids
    )
    started_all = time.perf_counter()
    _demotions_at_start = _demotion_mark()
    if constraint is not None:
        # The repetition trimmer retracts committed tokens, which would
        # desync the grammar matcher; constrained output is schema-shaped.
        repetition_stop = False
    repetition_config = _repetition_stop_config(bool(repetition_stop))
    repetition_long_cycle = _long_cycle_stop(repetition_config)
    repetition_result: RepetitionStopResult | None = None
    memory_stop: dict[str, Any] | None = None
    # F35 → 2.8.3: armed uncapped streams hold a detector-window tail off
    # the wire ONLY while the tail shows a forming loop (candidate-gated —
    # see _RepetitionStreamGate; the 2.8.0-2.8.2 unconditional holdback
    # froze every desktop chat for ~8-11 s around the arming threshold).
    # emit_new_tokens applies the limit and the post-loop reconcile flushes
    # the tail once the trim decision is known. Disarmed requests keep the
    # exact historical emit batching (window 0 short-circuits).
    _stream_gate = _RepetitionStreamGate(
        repetition_config,
        _repetition_stream_holdback_tokens(repetition_config)
        if token_callback is not None
        else 0,
    )
    draft_time = verify_time = 0.0
    verify_forward_time = 0.0
    verify_eval_time = 0.0
    verify_logits_eval_time = 0.0
    verify_hidden_eval_time = 0.0
    verify_joint_eval_time = 0.0
    verify_target_distribution_time = 0.0
    target_distribution_materialized_rows = 0
    target_distribution_materialized_windows = 0
    lazy_bonus_verify_calls = 0
    lazy_bonus_commit_time = 0.0
    verify_eval_unattributed_time = 0.0
    # Stable prompt-prefix boundary (aligned-boundary design, 2026-08-06):
    # the encoder reports where the transient trailing tool-continuation
    # hint begins; prefill span planning makes that position a chunk edge so
    # the existing gdn-boundary capture records recurrent state exactly
    # there. Absent metadata leaves every span byte-identical to today.
    _stable_prefix_len: int | None = None
    try:
        _raw_stable = (trace_metadata or {}).get("stable_prefix_len")
        if _raw_stable is not None:
            _stable_prefix_len = max(0, int(_raw_stable)) or None
    except (TypeError, ValueError):
        _stable_prefix_len = None
    _prompt_state_started = time.perf_counter()
    # One capacity plan per request, shared by the prefill (which sizes the
    # QSA buffers to the bank's rows), the fixed-M4 admission and the bank.
    fixed_m4_capacity_plan = FixedM4CapacityPlan.for_request(max_tokens, runtime=rt)
    one_copy_rows_target = prefill_rows_target(
        rt, len(prompt_ids), fixed_m4_capacity_plan
    )
    with (
        prefill_rows_scope(one_copy_rows_target),
        _smode_session.prefill_w4a8_scope()
        if _smode_session is not None
        else contextlib.nullcontext(),
    ):
        prompt_state = restore_or_prefill_prompt_state(
            rt,
            prompt_ids,
            vision_splice=vision_splice,
            base_hidden_variant=base_hidden_variant,
            mtp_hidden_variant=mtp_hidden_variant,
            mtp_history_policy=mtp_history_policy,
            session_bank=session_bank,
            restore_mode=session_restore_mode,
            session_id=session_id,
            template_hash=session_template_hash,
            draft_head_identity=session_draft_head_identity,
            policy_fingerprint=session_policy_fingerprint,
            prefill_callback=prefill_callback,
            # kvcache-v2: client disconnect aborts the prefill through the same
            # chunk-granular check the postcommit path uses — an abandoned agent
            # request must not pin the GPU for a full long-context prefill
            # (measured: an orphaned ~200k prefill blocked all sessions for
            # 10+ minutes, 2026-07-03).
            abort_check=abort_check,
            stable_prefix_len=_stable_prefix_len,
            store_prefix_snapshot=store_prefix_snapshot,
        )
    if _smode_session is not None:
        if _smode_session.maybe_convert_cache_to_tiered_rot_kv(prompt_state.trunk_cache):
            _smode_stack = _ACTIVE_SMODE_STACK.get()
            if _smode_stack is not None:
                _smode_stack.enter_context(_smode_session.tiered_rot_kv_attention_scope())
        _smode_session.compress_gdn_states_dv(prompt_state.trunk_cache, stage="post_prefill")
    _v3_c2f_head, _v3_c2f_install = _maybe_install_coarse_to_fine_draft_head(
        rt, sampler=sampler, draft_sampler=draft_sampler
    )
    _v3_c2f_base = dict(_v3_c2f_head.stats()) if _v3_c2f_head is not None else None
    if _v3_c2f_head is not None:
        _frspec_legacy_ids, _frspec_legacy_full = _installed_proposal_vocabulary(rt.model)
    prompt_state_total_time_s = time.perf_counter() - _prompt_state_started
    pre_first_token_setup_started = time.perf_counter()
    pre_first_token_setup_s = 0.0
    prompt_prefix_bank_commit: dict[str, object] = {}
    bank_commit_ids = prompt_ids
    if vision_splice is not None and session_bank is not None:
        # Same content-keyed view restore_or_prefill_prompt_state used; a
        # None here is impossible past its guard.
        from mtplx.vision.splice import vision_bank_key_ids

        bank_commit_ids = vision_bank_key_ids(prompt_ids, vision_splice) or prompt_ids
    if (
        commit_prompt_state_to_bank
        and session_bank is not None
        and session_id is not None
        and prompt_ids
        and (
            int(prompt_state.suffix_tokens) > 0
            # An identical prompt took its conversation's only copy as a
            # lease: banked again before the answer decodes into it, so a
            # cancelled answer leaves the conversation where it was.
            or (
                one_copy_runtime(rt)
                and str(prompt_state.restore_mode).endswith("reference_lease")
            )
        )
    ):
        commit_started = time.perf_counter()
        commit_snapshot_done = commit_started
        try:
            # Issue #121 root cause (measured 2026-07-16): this commit is
            # the PRIMARY store for tool-session turns and it dropped the
            # recurrent boundaries the prefill captured/inherited. Every
            # descendant entry was boundary-less, so hybrid-model
            # near-prefix restores fail-closed (no_snapshot_coverage) and
            # agent turns pinned on the oldest clean-prefix entry while
            # skip% decayed (78%->52% over 12 turns in the replay).
            prompt_boundaries = list(
                getattr(prompt_state, "gdn_boundaries", None) or []
            )
            if one_copy_runtime(rt):
                # One-copy store: a lease on the live cache plus a recurrent
                # anchor at the prompt's end. Decode keeps writing into the
                # leased buffers; a restore of this entry trims the attention
                # layers and takes the anchor for the recurrent ones
                # (session_bank._lease_advance), so the post-decode cache can
                # never serve under the pre-decode prefix.
                prompt_bank_fields = prompt_lease_fields(
                    prompt_state.trunk_cache,
                    committed_mtp_cache=prompt_state.committed_mtp_cache,
                    hidden=prompt_state.hidden,
                    prompt_len=len(prompt_ids),
                    boundaries=prompt_boundaries,
                    runtime=rt,
                    resumed_at=int(prompt_state.cached_tokens),
                    lease_point=prompt_state.lease_point,
                )
            else:
                # This prompt cache is committed before decode continues and
                # mutates the same KV/MTP objects. A live reference lease
                # here can restore a post-decode cache under a pre-decode
                # token prefix on the next OpenCode turn. Store a real
                # snapshot or skip; generation-final/postcommit snapshots are
                # the safe places for live leases.
                prompt_bank_fields = {
                    "keep_live_ref": False,
                    "mtp_history_snapshot": (
                        snapshot_cache(prompt_state.committed_mtp_cache)
                        if prompt_state.committed_mtp_cache is not None
                        else None
                    ),
                    "mtp_history_cache_ref": None,
                    "gdn_boundaries": prompt_boundaries,
                }
            commit_snapshot_done = time.perf_counter()
            commit_put_timing: dict[str, object] = {}
            entry = session_bank.put(
                runtime=rt,
                token_ids=list(bank_commit_ids),
                cache=prompt_state.trunk_cache,
                logits=prompt_state.logits,
                hidden=prompt_state.hidden,
                hidden_variant=base_hidden_variant,
                session_id=session_id,
                template_hash=session_template_hash,
                mtp_history_policy=prompt_state.mtp_history_policy,
                draft_head_identity=session_draft_head_identity,
                policy_fingerprint=session_policy_fingerprint,
                snapshot_epoch=len(prompt_ids),
                mtp_snapshot_epoch=len(prompt_ids)
                if prompt_state.committed_mtp_cache is not None
                else None,
                timing_out=commit_put_timing,
                **prompt_bank_fields,
            )
            put_done = time.perf_counter()
            prompt_prefix_bank_commit = {
                "stored": entry is not None,
                "mode": "prompt_prefix",
                "reason": (
                    "committed_prompt_prefix"
                    if entry is not None
                    else "sessionbank_snapshot_skipped"
                ),
                "prefix_len": int(
                    entry.prefix_len if entry is not None else len(prompt_ids)
                ),
                "nbytes": int(entry.nbytes if entry is not None else 0),
                "elapsed_s": put_done - commit_started,
                "mtp_snapshot_elapsed_s": commit_snapshot_done - commit_started,
                "put_elapsed_s": put_done - commit_snapshot_done,
                "put_timing": commit_put_timing,
                "cached_tokens": int(prompt_state.cached_tokens),
                "suffix_tokens": int(prompt_state.suffix_tokens),
            }
        except BaseException as exc:
            prompt_prefix_bank_commit = {
                "stored": False,
                "mode": "prompt_prefix",
                "reason": f"prompt_prefix_commit_error:{type(exc).__name__}",
                "elapsed_s": time.perf_counter() - commit_started,
                "mtp_snapshot_elapsed_s": max(
                    0.0, commit_snapshot_done - commit_started
                ),
            }
    cache = prompt_state.trunk_cache
    logits = prompt_state.logits
    hidden = prompt_state.hidden
    mtp_history_cache = prompt_state.committed_mtp_cache
    mtp_history_policy = prompt_state.mtp_history_policy
    mtp_history_position_base = int(prompt_state.mtp_history_position_base)
    prompt_eval_time = prompt_state.prompt_eval_time_s
    prompt_target_prefill_time = max(
        0.0, prompt_eval_time - prompt_state.prompt_mtp_history_time_s
    )
    target_time = prompt_target_prefill_time
    # Prompt-phase MTP-history time is reported in prompt_mtp_history_time_s
    # only. draft_time_s stays a decode-window bucket, matching generate_mtp1
    # and generate_mtpa (folding it here made exported stats show
    # draft > decode-elapsed at long context).
    # An image request that ropes through the request context (Flash-Next with
    # a position table) may only meet a fixed-capacity QSA bank through the
    # fixed-M4 admission below, which hands the bank the request's rotary
    # delta. Every other compiled route promotes caches without one, so it
    # stays off such a request.
    _context_roped_request = _vision_rope_request(vision_splice)
    # A dense-path image request that the admission above let through: every
    # cache the compiled routes promote owns this delta (rope_origin), so
    # the graph bank and the verify bank below rotate where the eager route
    # does. None for text requests, sequential image requests and refusals.
    _dense_rope_delta = (
        int(_dense_mrope_request.delta)
        if _dense_mrope_request is not None and _dense_admitted
        else None
    )
    graphbank = (
        SpecDecodeGraphBank(
            rt, capture_backend=verify_core_backend, rope_delta=_dense_rope_delta
        )
        if verify_strategy in {"graphbank", "graphbank_capture_commit"}
        and _dense_admitted
        and not _context_roped_request
        else None
    )
    generic_compiled_target_prefix = (
        target_prefix_verify
        and not exact_a3b_target_prefix
        and _env_truthy("MTPLX_COMPILED_TARGET_PREFIX")
    )
    # Image requests take the compiled verifier too: the verify bank owns the
    # request's rotary delta next to its logical offset, so no position table
    # is ever sliced by a tensor offset (_qwen4_vision_compiled_verify_admission
    # names the shapes and settings that stay eager).
    fixed_m4_admission: dict[str, object] = {}
    qwen4_fixed_m4_compiled_verify, fixed_m4_rope_delta = _qwen4_fixed_m4_admission(
        rt,
        vision_splice=vision_splice,
        prompt_ids=prompt_ids,
        bank_key_ids=bank_commit_ids,
        verify_strategy=verify_strategy,
        compiled_mode=_compiled_verify_mode,
        max_tokens=max_tokens,
        cached_tokens=int(getattr(prompt_state, "cached_tokens", 0) or 0),
        speculative_depth=speculative_depth,
        session_bank=session_bank,
        receipt=fixed_m4_admission,
        capacity_plan=fixed_m4_capacity_plan,
        held_cache=prompt_state.trunk_cache if one_copy_runtime(rt) else None,
    )
    if qwen4_fixed_m4_compiled_verify:
        if one_copy_runtime(rt):
            fixed_m4_capacity_plan.admit_growth = lambda need: _qwen4_fixed_m4_layer_fits(
                rt, need, session_bank=session_bank, protect_ids=bank_commit_ids,
            )
            # Buffers the prefill left at other rows than the bank's become
            # the bank's own, one layer at a time, before it adopts them.
            qwen4_fixed_m4_compiled_verify = _qwen4_fixed_m4_resize_held(
                rt, cache, fixed_m4_capacity_plan, fixed_m4_admission,
                session_bank=session_bank, protect_ids=bank_commit_ids,
            )
        else:
            fixed_m4_capacity_plan.admit_growth = lambda need: _qwen4_fixed_m4_layer_fits(
                rt, need,
            )
    _generic_compiled_verify = (
        verify_strategy in {"capture_commit", "graphbank_capture_commit"}
        or generic_compiled_target_prefix
    )
    if (
        _context_roped_request
        and (
            (_compiled_verify_mode != "off" and _generic_compiled_verify)
            or verify_strategy in {"graphbank", "graphbank_capture_commit"}
        )
        # One count per request: a refusal of the fixed-M4 lane above has
        # already said why this image request verifies eager.
        and fixed_m4_admission.get("reason") not in _VISION_COMPILED_VERIFY_REFUSALS
    ):
        _note_demotion(
            "vision_request_eager_verify", _VISION_GENERIC_BANK_EAGER_REASON
        )
    _older_fp16_long = _dense_older_fp16_long(rt, cache, len(prompt_ids))
    if _older_fp16_long and _compiled_verify_mode != "off" and _generic_compiled_verify:
        _note_demotion("dense_older_fp16_long_eager", _DENSE_OLDER_FP16_LONG_REASON)
    compiled_verify_bank = (
        CompiledVerifyBank(
            rt,
            max_verify_len=(
                4
                if qwen4_fixed_m4_compiled_verify
                else _compiled_verify_width_for_depth(speculative_depth)
            ),
            request_max_tokens=max_tokens,
            capacity_plan=fixed_m4_capacity_plan if qwen4_fixed_m4_compiled_verify else None,
            abort_check=abort_check,
            primary_width=int(speculative_depth) + 1 if speculative_depth else None,
            capture_backend=verify_core_backend,
            parity=_compiled_verify_mode == "parity",
            parity2=_compiled_verify_mode == "parity2",
            # Warm restores hand this generation exact-size KV buffers; the
            # bank defers its first round(s) to eager so the O(context)
            # promotion copy lands after TTFT, not inside it. cached_tokens
            # is 0 on cold prompts and the restored prefix length on hits.
            restored_tokens=int(getattr(prompt_state, "cached_tokens", 0) or 0),
            # A dense-path image request: every container this bank promotes
            # rotates at offset + delta and its verify step takes the delta
            # as a graph input (the text trace is untouched).
            rope_delta=_dense_rope_delta,
        )
        if _compiled_verify_mode != "off"
        and _dense_admitted
        and not _older_fp16_long
        and not (_smode_session is not None and bool(_smode_session.tiered_kv_adapters))
        and (
            (_generic_compiled_verify and not _context_roped_request)
            or qwen4_fixed_m4_compiled_verify
        )
        else None
    )
    if (
        token_callback is not None
        and compiled_verify_bank is not None
        and one_copy_runtime(rt)
    ):
        # A cancelled answer raises out of the callback; the prompt's lease
        # must not keep the verifier's adapters (one_copy.hand_back_on_raise).
        token_callback = hand_back_on_raise(
            token_callback, compiled_verify_bank, lambda: cache
        )
    _dense_would_compile = (
        _compiled_verify_mode != "off" and _generic_compiled_verify
    ) or verify_strategy in {"graphbank", "graphbank_capture_commit"}
    if _dense_mrope_request is not None:
        if not _dense_admitted and _dense_would_compile:
            # This request would have had the compiled verifier or the graph
            # bank; it runs the eager verifier instead, and says why.
            _note_demotion(
                "vision_request_eager_verify",
                _VISION_COMPILED_VERIFY_REFUSALS[_dense_admission["refusal"]],
            )
        if mtp_history_cache is not None and _mtp_cache_offset(
            mtp_history_cache
        ) != len(prompt_ids) - 1:
            # Fully cached prompt: no suffix prefill ran to look at the
            # restored draft history, so look here (same rule as there).
            _dense_mrope_release_draft_head(
                _dense_mrope_request, _DRAFT_HEAD_MISALIGNED_RESTORE_REASON
            )
    # The request record's answer for the dense family (the sibling of
    # fixed_m4_admission): which route ran, and why. Filled on every request
    # of a model that carries the dense image position adapter, so a text
    # control and an image request read the same way.
    compiled_verify_admission: dict[str, object] = {}
    if _dense_mrope_capable(rt) or _dense_mrope_request is not None:
        from .kernels.dense_causal_attention import OLDER_FP16_LONG

        _dense_engaged = compiled_verify_bank is not None or graphbank is not None
        compiled_verify_admission = {
            "family": "dense",
            "positions": _dense_admission["positions"],
            "rope_delta": _dense_admission["rope_delta"],
            "images": _dense_admission["images"],
            "engaged": _dense_engaged,
            "reason": (
                _dense_admission["refusal"]
                if not _dense_admitted
                else "admitted"
                if _dense_engaged
                else OLDER_FP16_LONG
                if _older_fp16_long
                else "compiled_verify_off"
                if _compiled_verify_mode == "off"
                else "verify_strategy_not_compiled"
            ),
            **(
                {"draft_core_forced": _dense_admission["draft_core_forced"]}
                if "draft_core_forced" in _dense_admission
                else {}
            ),
        }
    batch_target_arrays = (
        _batch_target_arrays_enabled() if "MTPLX_BATCH_TARGET_ARRAYS" in os.environ
        else compiled_verify_bank is not None and bool(getattr(rt, "dense_verify_default", False))
    )
    lazy_target_distributions = _lazy_target_distributions_enabled()
    if compiled_verify_bank is not None and not qwen4_fixed_m4_compiled_verify:
        # A request whose rounds read the support of all their verify rows
        # after the forward (the batched read, on the model's raw logits): the
        # generic bank's compiled steps make that read themselves, inside the
        # verify program, as the fixed-M4 lane's install below does for its
        # step. None keeps every step as it was. A request with Loop Guard or
        # Thinking Guard configured is left out too: while a guard steers, the
        # round reads its overlaid rows the usual way, so a read made in the
        # step would be made and never used.
        compiled_verify_bank.set_step_read(
            sampler
            if sampler.temperature > 0
            and constraint is None
            and batch_target_arrays
            and not lazy_target_distributions
            and not _loop_guard_config.enabled
            and not (thinking_guard is not None and thinking_guard.enabled)
            else None
        )
    if (
        qwen4_fixed_m4_compiled_verify
        and compiled_verify_bank is not None
        # "on", or "parity2": the installed lane's own instrument, every round
        # compared against the eager verifier. The admission refuses "parity".
        and _compiled_verify_mode in ("on", "parity2")
    ):
        # The install keys and binds the shared verify trace, so it must see
        # the same kernel route the request's verify forwards run under
        # (main keys shared traces on exact_verify / row_stable_verify for
        # the greedy contract).
        with (
            exact_verify(sampler.temperature <= 0),
            row_stable_verify(sampler.temperature <= 0),
        ):
            compiled_verify_bank.install_fixed_m4(
                cache,
                prompt_ids=prompt_ids,
                hidden_variant=base_hidden_variant,
                # An image request: every QSA bank rotates at offset + delta
                # and the replayed trace takes the delta as an input.
                rope_delta=fixed_m4_rope_delta,
                # A request whose rounds read the support of all their verify
                # rows after the forward (the batched read, on the model's
                # raw logits): the step makes that read itself.
                read_sampler=(
                    sampler
                    if sampler.temperature > 0
                    and constraint is None
                    and batch_target_arrays
                    and not lazy_target_distributions
                    else None
                ),
            )
    a3b_target_prefix_route = None
    a3b_rebase_state = None  # stashed post-primary state for a deferred correction
    snapshot_time = accept_time = rollback_time = repair_time = 0.0
    commit_time = capture_commit_time = 0.0
    bonus_time = 0.0
    online_hidden_corrector_time = 0.0
    tokens: list[int] = []
    # Grammar-constrained decoding (#186 phase 3): the matcher advances only
    # through committed tokens (synced once per cycle after the primary);
    # speculative windows are clamped to the matcher's legal prefix before
    # commit, so drafts stay unmasked and correctness is target-side only.
    constraint_synced_tokens = 0
    # OpenAI-style presence/frequency penalties. When active, each token is
    # penalized by the counts of the completion-so-far (prompt excluded), and
    # every verified MTP position by its growing in-block prefix (exact
    # per-position semantics). Counts are rebuilt from `tokens` at each sample point — simple
    # and drift-proof; an incremental counter is a documented perf follow-up.
    _penalties_active = bool(sampler.presence_penalty) or bool(sampler.frequency_penalty)
    # Loop Guard: loop-armed DRY-style steering (see mtplx/loop_guard.py).
    # Disarmed = zero distribution impact (identity transform, fast paths kept).
    # Armed = target distributions get sparse anti-cycle penalties per position;
    # the draft proposal q stays untouched (proposal mismatch only costs
    # acceptance, never correctness).
    _loop_guard = LoopGuard(_loop_guard_config) if _loop_guard_config.enabled else None
    # Thinking Guard: surfaced reasoning-token budget (mtplx/thinking_guard.py).
    # Below budget = zero distribution impact; at budget the guard force-closes
    # the reasoning segment through the same target-side overlay slot the Loop
    # Guard uses (drafts stay untouched; rejections correct exactly).
    _thinking_guard = (
        ThinkingGuard(thinking_guard)
        if thinking_guard is not None and thinking_guard.enabled
        else None
    )

    def _steer_overlay(working: Sequence[int]) -> dict[int, float] | None:
        merged = (
            _loop_guard.penalties_for(working)
            if _loop_guard is not None and _loop_guard.armed
            else None
        )
        forced = (
            _thinking_guard.overlay_for(working)
            if _thinking_guard is not None and _thinking_guard.steering_active
            else None
        )
        if not forced:
            return merged
        if not merged:
            return forced
        combined = dict(merged)
        for token, value in forced.items():
            combined[token] = combined.get(token, 0.0) + value
        return combined

    events: list[dict] = []
    record_events = not _env_truthy("MTPLX_DROP_EVENTS")
    append_event = events.append if record_events else (lambda _event: None)
    accepted = rejected = drafted = 0
    bonus_tokens = correction_tokens = verify_calls = 0
    stop_origin: str | None = None
    if adaptive_policy is None and _adaptive_ev_depth.adaptive_ev_depth_enabled():
        _ev_candidates = _adaptive_ev_depth.parse_candidate_depths(
            os.environ.get("MTPLX_ADAPTIVE_EV_CANDIDATES"),
            max_verify_rows=15 if not (sampler.temperature <= 0 and row_stable_verify_enabled()) else 8,
        )
        adaptive_policy = _adaptive_ev_depth.AdaptiveEVDepthController.from_seed_cache(
            model_id=str(
                getattr(rt, "model_id", "")
                or getattr(getattr(rt, "model", None), "model_type", "unknown")
            ),
            sampler_kind=_adaptive_ev_depth.sampler_kind_key(
                sampler.temperature, top_p=sampler.top_p, top_k=sampler.top_k
            ),
            candidate_depths=_ev_candidates,
            initial_kv_len=len(prompt_ids),
        )
    if adaptive_policy is not None and getattr(adaptive_policy, "max_depth", 0) > speculative_depth:
        speculative_depth = int(adaptive_policy.max_depth)
    accepted_by_depth = [0 for _ in range(speculative_depth)]
    drafted_by_depth = [0 for _ in range(speculative_depth)]
    accept_probability_sum_by_depth = [0.0 for _ in range(speculative_depth)]
    # Head-cal 2a counters. Own denominators on purpose: the mean-accept-
    # probability field divides an evaluated-depths numerator by an
    # all-drafted denominator and under-reports at depth >= 2 after a
    # rejection truncates the cycle; these attribute only what was measured.
    _draft_conf_trace = _draft_confidence_trace() and sampler.temperature == 0
    _draft_conf_width_threshold = (
        _draft_confidence_width_threshold() if sampler.temperature == 0 else None
    )
    _draft_conf_needed = (
        _draft_conf_trace or _draft_conf_width_threshold is not None
    )
    # Fork-EV shadow telemetry (MTPLX_FORKEV_TELEMETRY, default off): H2 gate
    # pricing for margin-triggered B2 forks WITHOUT building the tree. None
    # when disabled — the hot path then carries a single `is not None` check
    # per round. Observe-only: reads host-side sparse draft distributions the
    # lane already materialized; never samples, never mutates trajectory.
    _forkev = ForkEVRecorder.from_env()
    draft_confidence_width_stops = 0
    draft_confidence_sum_by_depth = [0.0 for _ in range(speculative_depth)]
    draft_confidence_count_by_depth = [0 for _ in range(speculative_depth)]
    draft_confidence_accepted_sum_by_depth = [0.0 for _ in range(speculative_depth)]
    draft_confidence_accepted_count_by_depth = [0 for _ in range(speculative_depth)]
    draft_confidence_rejected_sum_by_depth = [0.0 for _ in range(speculative_depth)]
    draft_confidence_rejected_count_by_depth = [0 for _ in range(speculative_depth)]
    # Flat depth-major 10-bucket histograms (index = depth*10 + bucket) —
    # flat so the trace's list-aware snapshot-diff handles them unchanged.
    # Means alone already misled once (leg 2b: overlapping tails), so the
    # gate-vs-distill decision reads bucket shape, not means.
    draft_confidence_accepted_hist_flat = [
        0 for _ in range(speculative_depth * 10)
    ]
    draft_confidence_rejected_hist_flat = [
        0 for _ in range(speculative_depth * 10)
    ]
    deferred_correction_repairs = 0
    pending_primary: int | None = None
    online_hidden_deltas: dict[object, mx.array] = {}
    online_hidden_update_counts: dict[object, int] = {}
    online_hidden_apply_counts: dict[object, int] = {}
    correction_cache: dict[tuple[int, ...], int] = {}
    prompt_seeded_cache_keys: set[tuple[int, ...]] = set()
    prompt_correction_cache_hits = 0
    prompt_seed_stats = {"stores": 0, "collisions": 0, "skipped": 0}
    if prompt_correction_cache:
        seeded_cache, prompt_seed_stats = _seed_prompt_correction_cache(
            prompt_ids,
            max_depth=speculative_depth,
            min_depth=prompt_correction_cache_min_depth,
            key_policy=online_correction_cache_key,
        )
        correction_cache.update(seeded_cache)
        prompt_seeded_cache_keys = set(seeded_cache)
    correction_cache_hits = 0
    correction_cache_stores = 0
    adapter_ensemble_calls = 0
    adapter_ensemble_changed = 0
    adapter_ensemble_base_selected = 0
    adapter_ensemble_adapter_selected = 0
    adapter_ensemble_shared_selected = 0
    adapter_ensemble_fallbacks = 0
    topk_reranker_calls = 0
    topk_reranker_changed = 0
    topk_reranker_fallbacks = 0
    topk_reranker_selected_rank_sum = 0
    device_d2_core: dict[str, Any] | None = None
    device_d2_compile_time = 0.0
    device_d2_calls = 0
    device_d2_fallbacks = 0
    # k=2 (depth-2) compiled target-prefix: a chained 2-draft producer for the
    # [primary, d1, d2] verify, plus the two mid-window rebase states the last
    # verify_m3 returned (post-row-0, post-row-1).  Dormant for K1.
    compiled_k2_d2_core: dict[str, Any] | None = None
    a3b_m3_rebase0_state = None
    a3b_m3_rebase1_state = None
    device_core: dict[str, Any] | None = None
    device_core_compile_time = 0.0
    device_core_calls = 0
    device_core_fallbacks = 0
    greedy_confidence_sync_calls = 0
    greedy_confidence_token_reuses = 0
    streamed_token_count = 0
    mtp_history_materialize_every = max(
        0,
        int(os.environ.get("MTPLX_MTP_HISTORY_MATERIALIZE_EVERY") or 0),
    )
    late_depth_switch_after = max(
        0,
        int(os.environ.get("MTPLX_LATE_DEPTH_SWITCH_AFTER_TOKENS") or 0),
    )
    late_depth_before = int(
        os.environ.get("MTPLX_LATE_DEPTH_BEFORE") or speculative_depth
    )
    late_depth_after = int(
        os.environ.get("MTPLX_LATE_DEPTH_AFTER") or speculative_depth
    )
    mtp_position_mode = _resolve_runtime_mtp_position_mode(rt)
    mtp_position_cap = max(
        0,
        int(os.environ.get("MTPLX_MTP_POSITION_CAP") or 4096),
    )
    mtp_position_period = max(
        0,
        int(os.environ.get("MTPLX_MTP_POSITION_PERIOD") or 4096),
    )
    position_base_env = os.environ.get("MTPLX_MTP_POSITION_BASE")
    mtp_position_base = max(
        0,
        int(
            position_base_env
            if position_base_env is not None
            else (len(prompt_state.token_prefix) if mtp_position_mode == "absolute" else 0)
        ),
    )
    # Validate env spelling before a long generation starts.
    _mtp_position_offset(
        0,
        mode=mtp_position_mode,
        cap=mtp_position_cap,
        period=mtp_position_period,
        base=mtp_position_base,
    )

    def mtp_position_offset_for_cache(mtp_cache, ahead: int = 0) -> int | None:
        position_base = mtp_position_base
        if mtp_cache is mtp_history_cache and _mtp_history_uses_committed_cache(mtp_history_policy):
            position_base = mtp_history_position_base
        return _mtp_position_offset(
            _mtp_cache_offset(mtp_cache) + ahead,
            mode=mtp_position_mode,
            cap=mtp_position_cap,
            period=mtp_position_period,
            base=position_base,
        )

    mtp_history_tokens_since_materialize = 0
    mtp_history_materialize_events = 0
    mtp_history_append_settle_time_s = 0.0
    mtp_history_final_settle_time_s = 0.0
    # Live history-cache bound (2026-08-28): in the committed-cache policies
    # the draft head's history cache (qwen4_exp: one QSA layer's KV + indexer
    # streams) grows one row per committed token during decode and nothing
    # trims it — the last_window policy windows only the prompt-side seed at
    # prefill. A 34k-token uncapped chat answer left a 34k-row draft cache
    # whose per-round cost grew all generation (86 -> 25 tok/s within one
    # request, receipted 2026-08-28). When the tokens APPENDED BY THIS
    # GENERATION cross the threshold, reset the cache and let it regrow: the
    # draft cache conditions acceptance only, so the reset is correctness-free
    # by the verify contract, and position continuity is kept through the
    # position base. Keyed on live appends, not absolute offset, so a
    # bank-restored long-session seed (e.g. a 30k-row agent history) is never
    # dropped at round 1 — only a generation that GROWS past the bound is.
    # "Appends" counts history ROWS (each round appends committed[1:]), which
    # runs ~tokens-minus-rounds: a 24.5k-token xhigh answer appends ~15.3k
    # rows, so the 16384 default engages around 26k generated tokens on a
    # 2.6-commit round mix. 0 disables. Default matches the last_window
    # engage threshold.
    mtp_history_live_reset_threshold = max(
        0,
        _env_int(
            "MTPLX_MTP_HISTORY_LIVE_RESET_THRESHOLD",
            _env_int("MTPLX_MTP_HISTORY_LAST_WINDOW_THRESHOLD", 16384),
        ),
    )
    mtp_history_live_resets = 0
    mtp_history_live_appended = 0
    clear_cache_every = _clear_cache_every()
    # Live-context latch (2026-08-28): _clear_cache_every() keys off the
    # PREFILL context var, so a short-prompt request that generates its way
    # past the threshold (uncapped chat: a 66-token prompt with a 34k-token
    # answer) never fired a single clear_cache — the MLX allocator cache grew
    # to 8.6G inside one request while per-round eval cost grew with it
    # (receipted 2026-08-28, Flash-Next chat lane). When auto mode resolved
    # to 0 at prefill, arm the long-context cadence the moment the LIVE
    # total (prompt + generated) crosses the same threshold.
    _clear_cache_prompt_tokens = len(prompt_state.token_prefix)
    _clear_cache_env_raw = (
        (os.environ.get("MTPLX_CLEAR_CACHE_EVERY") or "auto").strip().lower()
    )
    clear_cache_live_threshold = 0
    clear_cache_live_every = 0
    if (
        clear_cache_every <= 0
        and _clear_cache_env_raw == "auto"
        and _contiguous_dense_decode_prefill_enabled()
    ):
        clear_cache_live_threshold = max(
            1, _env_int("MTPLX_CLEAR_CACHE_EVERY_CONTEXT_THRESHOLD", 16384)
        )
        clear_cache_live_every = max(
            0, _env_int("MTPLX_CLEAR_CACHE_EVERY_LONG_CONTEXT", 1024)
        )
    clear_cache_tokens_since = 0
    clear_cache_observed_tokens = 0
    clear_cache_events = 0
    clear_cache_time_s = 0.0
    # A long prefill leaves its freed buffers in MLX's cache, in sizes the
    # answer never asks for again. On a cold 130,047-token prompt (window
    # n4a4, 12 Nov) the process held 97.7 GB for the first 120 tokens of the
    # answer against 92.1 GB of live arrays (MLX's own peak), until an
    # allocation made MLX give them back; a 512-token answer never reaches
    # the cadence's first clear at 1,024 tokens. With the long-context
    # cadence armed, the first round after a long prefill clears them.
    # A long conversation restored from SSD leaves them too, behind a short
    # suffix: the decode's read buffers and each layer's buffers from before
    # it grew. In window n4k1 (12 Nov, the built candidate, the Pi turn after
    # a cancelled one) a 118,096-token restore left 6.25 to 6.73 GB in MLX's
    # cache for the answer's first 1,041 tokens against 88.38 GB of live
    # arrays, until the cadence's first clear.
    clear_after_tokens = max(1, _env_int("MTPLX_CLEAR_CACHE_EVERY_CONTEXT_THRESHOLD", 16384))
    if clear_cache_every > 0 and (
        int(getattr(prompt_state, "suffix_tokens", 0) or 0) >= clear_after_tokens
        or (
            bool(getattr(prompt_state, "ssd_cache_hit", False))
            and int(getattr(prompt_state, "ssd_cached_tokens", 0) or 0) >= clear_after_tokens
        )
    ):
        clear_cache_tokens_since = clear_cache_every
    trunk_cache_materialize_every = max(
        0,
        int(os.environ.get("MTPLX_TRUNK_CACHE_MATERIALIZE_EVERY") or 0),
    )
    trunk_cache_materialize_tokens_since = 0
    trunk_cache_materialize_observed_tokens = 0
    trunk_cache_materialize_events = 0
    trunk_cache_materialize_time_s = 0.0
    state_rebase_every = max(
        0,
        int(os.environ.get("MTPLX_STATE_REBASE_EVERY") or 0),
    )
    state_rebase_tokens_since = 0
    state_rebase_observed_tokens = 0
    state_rebase_events = 0
    state_rebase_time_s = 0.0
    state_root_eval_enabled = _env_truthy("MTPLX_EVAL_STATE_ROOTS_ON_COMMIT")
    state_root_eval_include_mtp = os.environ.get(
        "MTPLX_EVAL_STATE_ROOTS_INCLUDE_MTP", "1"
    ).strip().lower() not in {"0", "false", "no", "off"}
    state_root_eval_include_live = os.environ.get(
        "MTPLX_EVAL_STATE_ROOTS_INCLUDE_LIVE", "1"
    ).strip().lower() not in {"0", "false", "no", "off"}
    defer_verify_hidden_eval = _defer_verify_hidden_eval_enabled()
    verify_hidden_mode = _verify_hidden_mode()
    state_root_eval_events = 0
    state_root_eval_time_s = 0.0
    state_root_eval_arrays = 0
    dirty_detach_mode = (
        (os.environ.get("MTPLX_DETACH_MODE") or "selected_slice_contiguous_eval")
        .strip()
        .lower()
        .replace("-", "_")
    )
    dirty_detach_components_env = os.environ.get("MTPLX_DETACH_COMPONENTS") or ""
    dirty_detach_component_filter = {
        item.strip().lower().replace("-", "_")
        for item in dirty_detach_components_env.split(",")
        if item.strip()
    }
    dirty_detach_supported_components = {"gdn", "conv", "attn"}
    dirty_detach_global_every = max(
        0,
        int(os.environ.get("MTPLX_DETACH_EVERY") or 0),
    )
    dirty_detach_cadences = {
        "gdn": max(
            0,
            int(os.environ.get("MTPLX_DETACH_GDN_EVERY") or dirty_detach_global_every),
        ),
        "conv": max(
            0,
            int(os.environ.get("MTPLX_DETACH_CONV_EVERY") or dirty_detach_global_every),
        ),
        "attn": max(
            0,
            int(os.environ.get("MTPLX_DETACH_ATTN_EVERY") or dirty_detach_global_every),
        ),
    }
    if dirty_detach_component_filter:
        dirty_detach_cadences = {
            key: value if key in dirty_detach_component_filter else 0
            for key, value in dirty_detach_cadences.items()
        }
    dirty_detach_enabled_components = sorted(
        component
        for component, cadence in dirty_detach_cadences.items()
        if component in dirty_detach_supported_components and cadence > 0
    )
    dirty_detach_tokens_since = {
        component: 0 for component in dirty_detach_supported_components
    }
    dirty_detach_observed_tokens = 0
    dirty_detach_events = 0
    dirty_detach_time_s = 0.0
    dirty_detach_arrays = 0
    dirty_detach_bytes = 0
    live_output_detach_enabled = _env_truthy("MTPLX_DETACH_LIVE_OUTPUTS")
    live_output_detach_mode = (
        (
            os.environ.get("MTPLX_DETACH_LIVE_OUTPUTS_MODE")
            or os.environ.get("MTPLX_DETACH_MODE")
            or "contiguous_eval"
        )
        .strip()
        .lower()
        .replace("-", "_")
    )
    live_output_detach_events = 0
    live_output_detach_time_s = 0.0
    live_output_detach_arrays = 0
    live_output_detach_bytes = 0
    capture_commit_detach_mode = (
        (os.environ.get("MTPLX_CAPTURE_COMMIT_DETACH_MODE") or dirty_detach_mode)
        .strip()
        .lower()
        .replace("-", "_")
    )
    capture_commit_detach_components_env = (
        os.environ.get("MTPLX_CAPTURE_COMMIT_DETACH_COMPONENTS") or ""
    )
    capture_commit_detach_component_filter = {
        item.strip().lower().replace("-", "_")
        for item in capture_commit_detach_components_env.split(",")
        if item.strip()
    }
    capture_commit_detach_global_every = max(
        0,
        int(os.environ.get("MTPLX_CAPTURE_COMMIT_DETACH_EVERY") or 0),
    )
    capture_commit_detach_cadences = {
        "gdn": max(
            0,
            int(
                os.environ.get("MTPLX_CAPTURE_COMMIT_DETACH_GDN_EVERY")
                or capture_commit_detach_global_every
            ),
        ),
        "conv": max(
            0,
            int(
                os.environ.get("MTPLX_CAPTURE_COMMIT_DETACH_CONV_EVERY")
                or capture_commit_detach_global_every
            ),
        ),
    }
    if capture_commit_detach_component_filter:
        capture_commit_detach_cadences = {
            key: value if key in capture_commit_detach_component_filter else 0
            for key, value in capture_commit_detach_cadences.items()
        }
    capture_commit_detach_enabled_components = sorted(
        component
        for component, cadence in capture_commit_detach_cadences.items()
        if component in dirty_detach_supported_components and cadence > 0
    )
    capture_commit_detach_tokens_since = {
        component: 0 for component in dirty_detach_supported_components
    }
    capture_commit_detach_observed_tokens = 0
    capture_commit_detach_events = 0
    capture_commit_detach_time_s = 0.0
    capture_commit_detach_arrays = 0
    capture_commit_detach_bytes = 0
    trace_verify_output_nbytes = 0
    trace_draft_output_nbytes = 0
    trace_mtp_history_append_nbytes = 0
    trace_accounting_time_s = 0.0
    trace_extra_metadata = dict(trace_metadata or {})
    if mtp_position_mode not in {"", "0", "off", "false", "default", "cache"}:
        trace_extra_metadata["mtp_position"] = {
            "mode": mtp_position_mode,
            "cap": int(mtp_position_cap),
            "period": int(mtp_position_period),
            "base": int(mtp_position_base),
        }
    if mtp_history_policy == "last_window":
        trace_extra_metadata["mtp_history_last_window"] = {
            "tokens": int(prompt_state.mtp_history_window_tokens),
            "position_base": int(prompt_state.mtp_history_position_base),
        }
    trace = _DecodeTrace(
        prompt_tokens=len(prompt_ids),
        max_tokens=max_tokens,
        speculative_depth=speculative_depth,
        sampler=sampler,
        verify_strategy=verify_strategy,
        verify_core=verify_core_backend.replace("_", "-"),
        mtp_history_policy=mtp_history_policy,
        mtp_cache_policy=mtp_cache_policy,
        trace_label=trace_label,
        trace_metadata=trace_extra_metadata,
    )
    trace_current_mtp_cache = mtp_history_cache

    # Route Tape (Pulse X-Ray): per-round route census. Off means off — when
    # disabled the only cost is one `route_tape.enabled` check per round. The
    # tape never routes through append_event (MTPLX_DROP_EVENTS nulls it in
    # production); it emits through the Flight Recorder sink or its own JSONL.
    # Never use trace_label here: the server's decode trace intentionally puts
    # a prompt preview in that label. The server sink replaces this standalone
    # opaque id with its canonical request id.
    route_tape = RouteTape(session_id or f"rt-{os.urandom(8).hex()}")

    def _route_counter_snapshot() -> dict[str, dict[str, int]]:
        from .attention_split import gqa_packed_route_bail_counts
        from .gdn_capture import gdn_capture_fallback_counts
        from .nax_verify import nax_qlinear_fallback_counts

        snap: dict[str, dict[str, int]] = {
            "nax_qlinear_fallback": dict(nax_qlinear_fallback_counts),
            "gdn_capture_fallback": dict(gdn_capture_fallback_counts),
            "gqa_packed_bail": dict(gqa_packed_route_bail_counts),
        }
        if compiled_verify_bank is not None:
            fb = getattr(compiled_verify_bank, "stats", {}).get("fallback_reasons")
            if fb:
                snap["bank_fallback"] = {str(k): int(v) for k, v in fb.items()}
        return snap

    _rt_prev = _route_counter_snapshot() if route_tape.enabled else {}
    # The installed fixed-M4 bank's capacity and the verify traces the bank
    # has paid, as the tape last reported them: a round carries a capacity
    # transition (a bucket edge crossed) and its own traces only when these
    # move. Read only when the tape is on.
    _rt_fixed_m4 = (
        compiled_verify_bank.fixed_m4_capacity_receipt()
        if route_tape.enabled and compiled_verify_bank is not None
        else None
    )
    _rt_traces = (
        int(compiled_verify_bank.stats.get("traces", 0))
        if route_tape.enabled and compiled_verify_bank is not None
        else 0
    )

    if route_tape.enabled:
        from .kernel_selfcheck import _DISABLED_LANES
        from .nax_verify import nax_available

        route_tape.emit(
            "route",
            "header",
            None,
            {
                "verify_strategy": verify_strategy,
                "verify_core": verify_core_backend,
                "draft_core": draft_core,
                "speculative_depth": int(speculative_depth),
                "sampler": {
                    "temperature": float(sampler.temperature),
                    "top_p": float(sampler.top_p),
                    "top_k": int(sampler.top_k),
                },
                "mtp_history_policy": mtp_history_policy,
                "mtp_cache_policy": mtp_cache_policy,
                "cache_class": type(cache[0]).__name__ if cache else None,
                "cache_physical_capacity": getattr(cache[0], "capacity", None) if cache else None,
                "disabled_lanes": sorted(_DISABLED_LANES),
                "nax_available": bool(nax_available()),
                "prompt_tokens": len(prompt_ids),
                "max_tokens": int(max_tokens),
                # capacity, capacity_bucket, rows_gather, base_offset of the
                # installed fixed-M4 bank; None off that lane.
                "fixed_m4": _rt_fixed_m4,
            },
        )

    def emit_round(event: dict) -> None:
        """Single choke point for round completion: preserves append_event
        semantics and emits the per-round route census when the tape is on."""
        append_event(event)
        if not route_tape.enabled:
            return
        nonlocal _rt_prev, _rt_fixed_m4, _rt_traces
        cur = _route_counter_snapshot()
        deltas = {
            name: counter_deltas(_rt_prev.get(name, {}), counts)
            for name, counts in cur.items()
        }
        _rt_prev = cur
        capacity_transition = None
        verify_traces = 0
        if compiled_verify_bank is not None:
            fixed_m4 = compiled_verify_bank.fixed_m4_capacity_receipt()
            if (
                fixed_m4 is not None
                and _rt_fixed_m4 is not None
                and fixed_m4["capacity"] != _rt_fixed_m4["capacity"]
            ):
                capacity_transition = {
                    "from": _rt_fixed_m4["capacity"],
                    "to": fixed_m4["capacity"],
                    "bucket": fixed_m4["capacity_bucket"],
                    "rows_gather": fixed_m4["rows_gather"],
                }
            _rt_fixed_m4 = fixed_m4
            traces = int(compiled_verify_bank.stats.get("traces", 0))
            verify_traces = traces - _rt_traces
            _rt_traces = traces
        verify_route = event.get("verify_route") or "not_run"
        verify_width = event.get("verify_width")
        if verify_width is None:
            verify_width = 0 if verify_route == "not_run" else None
        commit_route = event.get("commit_route")
        if not commit_route:
            context_copy = event.get("context_copy") or {}
            if event.get("capture_repair") == "route_pending_correction":
                commit_route = "rebase_deferred"
            elif context_copy.get("disabled"):
                commit_route = "rollback_reforward"
            elif context_copy.get("block"):
                commit_route = (
                    "capture_commit"
                    if int(context_copy.get("accepted") or 0)
                    < int(context_copy["block"])
                    else "verify_retained"
                )
            elif verify_route != "not_run":
                commit_route = "verify_retained"
            else:
                commit_route = "primary_only"
        required = {
            "verify_route": verify_route,
            "commit_route": commit_route,
            "verify_width": verify_width,
            "accepted_depths": event.get("accepted_depths"),
        }
        incomplete = [key for key, value in required.items() if value is None]
        route_tape.emit(
            "route",
            "round",
            event.get("step"),
            {
                "depth": event.get("depth"),
                "requested_depth": event.get("requested_depth"),
                "verify_strategy": event.get("verify_strategy"),
                "verify_core": event.get("verify_core"),
                "draft_core": event.get("draft_core"),
                **required,
                "complete": not incomplete,
                "incomplete_fields": incomplete,
                "rejected_at_depth": event.get("rejected_at_depth"),
                "bonus_token": event.get("bonus_token") is not None,
                "drafts": [
                    {
                        "depth": d.get("depth"),
                        "accepted": d.get("accepted"),
                        "accept_probability": d.get("accept_probability"),
                    }
                    for d in (event.get("drafts") or [])
                    if isinstance(d, dict)
                ],
                "timing_s": event.get("timing_s"),
                "cache_offset": _cache_offset(cache),
                "fallback_deltas": {k: v for k, v in deltas.items() if v},
                # Compiled verify traces this round paid (MLX traces a new
                # input-shape signature once per process), and the fixed-M4
                # capacity change that caused one, when the bank grew.
                "verify_traces": verify_traces,
                "fixed_m4_capacity": capacity_transition,
                "draft_core_error": event.get("draft_core_error"),
                "context_copy": event.get("context_copy"),
            },
        )

    def own_live_output_leaf(value: Any) -> Any:
        nonlocal live_output_detach_events
        nonlocal live_output_detach_time_s
        nonlocal live_output_detach_arrays
        nonlocal live_output_detach_bytes
        if not live_output_detach_enabled or value is None:
            return value
        started_detach = time.perf_counter()
        detached = detach_array_leaf(value, mode=live_output_detach_mode)
        live_output_detach_time_s += time.perf_counter() - started_detach
        if isinstance(detached, mx.array):
            live_output_detach_events += 1
            live_output_detach_arrays += 1
            live_output_detach_bytes += int(detached.nbytes)
        return detached

    def own_live_logits_hidden(logit_leaf: Any, hidden_leaf: Any) -> tuple[Any, Any]:
        return own_live_output_leaf(logit_leaf), own_live_output_leaf(hidden_leaf)

    if live_output_detach_enabled:
        logits, hidden = own_live_logits_hidden(logits, hidden)

    def settle_mtp_history(mtp_cache) -> float:
        """Schedule whatever the draft history cache still holds unevaluated.

        The history is written in two places: a draft forward stages its
        primary row in the committed history, and each round's commit
        appends the verified rows (``MTPLX_LAZY_MTP_HISTORY_APPEND`` leaves
        that append for the next draft, which reads the history and
        evaluates it together with itself). Nothing guarantees such a
        reader: a proposal served from the correction cache never reads the
        draft that staged a row; a rejection under the capture commit leaves
        the correction's row to the next round's draft, so its commit
        appends nothing; and a context-copy round, a substituted draft and a
        fresh draft cache append without evaluating the committed history. A
        state rebase installs a cache whose prefill append is still lazy. Unread writes stack into one graph that keeps every
        round's rows alive, and on a QSA draft head the Metal shared event of
        each round that computed them; the session bank snapshots that graph
        with the final state (#544).

        Every history commit therefore starts here, whether or not it
        appends anything, and the generation ends here: at most one round's
        writes are pending at any time, and none leaves the generation
        unscheduled. ``mx.async_eval`` returns once the work is handed to
        the GPU, without an explicit wait (MLX itself may wait when its task
        queue is full or memory is short); when a draft has already evaluated
        the history nothing is left to schedule.
        """

        started_settle = time.perf_counter()
        leaves = _history_state_arrays(mtp_cache)
        if leaves:
            mx.async_eval(*leaves)
        return time.perf_counter() - started_settle

    def settle_before_history_commit(mtp_cache, *, after_decode: bool) -> float:
        """``settle_mtp_history`` for a commit, in the matching counter."""

        nonlocal mtp_history_append_settle_time_s, mtp_history_final_settle_time_s
        settled = settle_mtp_history(mtp_cache)
        if after_decode:
            mtp_history_final_settle_time_s += settled
        else:
            mtp_history_append_settle_time_s += settled
        return settled

    def flush_pending_mtp_advance(target_cache, *, after_decode: bool = False) -> float:
        nonlocal _pending_mtp_advance, mtp_history_live_appended
        pending = _pending_mtp_advance
        if pending is None or target_cache is None:
            return 0.0
        _pending_mtp_advance = None
        if (
            _qwen4_mtp_adv_prog is not None
            and mtp_position_offset_for_cache(target_cache) is None
        ):
            t0 = time.perf_counter()
            res = _qwen4_mtp_adv_prog.advance(
                pending.hidden,
                pending.tokens,
                target_cache,
                committed=len(tokens),
                rope_delta=fixed_m4_rope_delta,
            )
            if res is not None:
                if target_cache is mtp_history_cache:
                    mtp_history_live_appended += res.rows
                return time.perf_counter() - t0
        return append_mtp_history(
            target_cache, pending.hidden, list(pending.tokens), after_decode=after_decode
        )

    def append_mtp_history(
        mtp_cache,
        hidden_states: mx.array,
        token_ids: list[int],
        *,
        after_decode: bool = False,
    ) -> float:
        """Commit ``token_ids`` to the draft history, which may be none.

        A commit with nothing to append still ends a round whose draft may
        have staged a row nothing read, so it schedules the history too.
        ``after_decode`` marks the final pending-token commit, which runs
        after the measured decode window.
        """

        nonlocal mtp_history_tokens_since_materialize, mtp_history_materialize_events
        nonlocal trace_mtp_history_append_nbytes, trace_accounting_time_s
        nonlocal mtp_history_live_appended
        flushed = (
            flush_pending_mtp_advance(mtp_cache, after_decode=after_decode)
            if (mtp_cache is mtp_history_cache and _pending_mtp_advance is not None)
            else 0.0
        )
        settled = flushed + settle_before_history_commit(mtp_cache, after_decode=after_decode)
        if not token_ids:
            return settled
        if (
            _qwen4_mtp_adv_prog is not None
            and 1 <= len(token_ids) <= _qwen4_mtp_advance.MAX_WINDOW
            and mtp_position_offset_for_cache(mtp_cache) is None
            and not trace.enabled
        ):
            t0 = time.perf_counter()
            adv_res = _qwen4_mtp_adv_prog.advance(
                hidden_states,
                token_ids,
                mtp_cache,
                committed=len(tokens),
                rope_delta=fixed_m4_rope_delta,
            )
            if adv_res is not None:
                if mtp_cache is mtp_history_cache:
                    mtp_history_live_appended += adv_res.rows
                return settled + (time.perf_counter() - t0)
        if mtp_cache is mtp_history_cache:
            mtp_history_live_appended += len(token_ids)
        if trace.enabled:
            trace_accounting_started = time.perf_counter()
            trace_mtp_history_append_nbytes += _tree_nbytes(hidden_states) + (
                8 * len(token_ids)
            )
            trace_accounting_time_s += time.perf_counter() - trace_accounting_started
        hidden_states = own_live_output_leaf(hidden_states)
        mtp_history_tokens_since_materialize += len(token_ids)
        force_eval = (
            mtp_history_materialize_every > 0
            and mtp_history_tokens_since_materialize >= mtp_history_materialize_every
        )
        elapsed = _append_mtp_history(
            rt,
            mtp_cache,
            hidden_states,
            token_ids,
            phase="ar_decode",
            mtp_hidden_variant=mtp_hidden_variant,
            position_offset=mtp_position_offset_for_cache(mtp_cache),
            force_eval=force_eval,
        )
        if force_eval:
            mtp_history_materialize_events += 1
            mtp_history_tokens_since_materialize = 0
        return settled + elapsed

    def reconcile_mtp_indexer_history(
        mtp_cache,
        *,
        cycle_offset: int,
        committed_tokens: list[int],
        primary_hidden: mx.array,
        authoritative_after_primary: mx.array,
    ) -> float:
        """Retain only exact draft cache rows, then append target rows.

        A normal MTP chain's first cache row is already authoritative: it
        consumes ``primary_hidden`` and the primary token.  Later rows consume
        recursively predicted hidden and must be overwritten from target
        verify/repair hidden.  A substitute draft source can skip the MTP
        head entirely; in that case the observed offset has not advanced and
        the primary must be appended too.  Precomputing this distinction keeps
        rollback and the QSA indexer's raw/pooled frontiers in lockstep.
        """

        if not committed_tokens:
            raise ValueError("committed MTP history cannot be empty")
        plan = precompute_mtp_indexer_replay(
            cycle_offset=cycle_offset,
            observed_offset=_mtp_cache_offset(mtp_cache),
        )
        _rollback_mtp_cache(mtp_cache, plan.rollback_offset)
        history_tokens = list(plan.reappend_tokens(committed_tokens))
        rows_needed = plan.authoritative_hidden_rows(len(committed_tokens))
        if not history_tokens:
            # The draft staged every committed row; nothing is reappended,
            # and the staged rows may be unread.
            return append_mtp_history(mtp_cache, primary_hidden, [])
        if plan.primary_staged:
            history_hidden = authoritative_after_primary[:, :rows_needed, :]
        else:
            continuation_rows = max(0, rows_needed - 1)
            if continuation_rows:
                history_hidden = mx.concatenate(
                    [
                        primary_hidden[:, :1, :],
                        authoritative_after_primary[:, :continuation_rows, :],
                    ],
                    axis=1,
                )
            else:
                history_hidden = primary_hidden[:, :1, :]
        if int(history_hidden.shape[1]) != len(history_tokens):
            raise RuntimeError(
                "MTP replay metadata/hidden rows disagree: "
                f"{len(history_tokens)} tokens vs {history_hidden.shape[1]} rows"
            )
        return append_mtp_history(mtp_cache, history_hidden, history_tokens)

    def maybe_eval_state_roots(event: dict[str, Any], current_tokens: int) -> None:
        nonlocal state_root_eval_events, state_root_eval_time_s
        nonlocal state_root_eval_arrays
        if not state_root_eval_enabled:
            return
        arrays = _tree_mx_arrays(cache)
        if state_root_eval_include_mtp:
            arrays.extend(_tree_mx_arrays(trace_current_mtp_cache))
        if state_root_eval_include_live:
            arrays.extend(_tree_mx_arrays(logits))
            arrays.extend(_tree_mx_arrays(hidden))
        deduped: list[mx.array] = []
        seen_arrays: set[int] = set()
        for array in arrays:
            array_id = id(array)
            if array_id in seen_arrays:
                continue
            seen_arrays.add(array_id)
            deduped.append(array)
        if not deduped:
            return
        started_eval = time.perf_counter()
        _eval(*deduped)
        elapsed_eval = time.perf_counter() - started_eval
        state_root_eval_events += 1
        state_root_eval_time_s += elapsed_eval
        state_root_eval_arrays += len(deduped)
        event["state_root_eval"] = {
            "current_tokens": int(current_tokens),
            "arrays": int(len(deduped)),
            "elapsed_s": float(elapsed_eval),
            "include_mtp": bool(state_root_eval_include_mtp),
            "include_live": bool(state_root_eval_include_live),
        }
        _add_timing(event, "state_root_eval", elapsed_eval)

    def maybe_rebase_decode_state(current_tokens: int) -> None:
        nonlocal cache, logits, hidden, mtp_history_cache, trace_current_mtp_cache
        nonlocal target_time, draft_time
        nonlocal state_rebase_tokens_since, state_rebase_observed_tokens
        nonlocal state_rebase_events, state_rebase_time_s
        nonlocal _batched_target_tokens, _pending_mtp_advance
        if state_rebase_every <= 0 or current_tokens <= 0:
            return
        if current_tokens < state_rebase_observed_tokens:
            state_rebase_observed_tokens = current_tokens
            return
        delta_tokens = current_tokens - state_rebase_observed_tokens
        if delta_tokens <= 0:
            return
        state_rebase_observed_tokens = current_tokens
        state_rebase_tokens_since += delta_tokens
        if state_rebase_tokens_since < state_rebase_every:
            return
        prefix_tokens = list(prompt_ids) + [
            int(token) for token in tokens[:current_tokens]
        ]
        started_rebase = time.perf_counter()
        if vision_splice is not None:
            # The rebase replays the full prompt, so the splice queue
            # must rewind to serve the image rows again.
            vision_splice.reset()
        rebased = restore_or_prefill_prompt_state(
            rt,
            prefix_tokens,
            vision_splice=vision_splice,
            base_hidden_variant=base_hidden_variant,
            mtp_hidden_variant=mtp_hidden_variant,
            mtp_history_policy=mtp_history_policy,
            session_bank=None,
        )
        state_rebase_time_s += time.perf_counter() - started_rebase
        state_rebase_events += 1
        state_rebase_tokens_since = 0
        cache = rebased.trunk_cache
        logits = rebased.logits
        hidden = rebased.hidden
        # `logits` is now a fresh full-prefill row — deliberately a DIFFERENT
        # computation from this cycle's verify_logits (that is this knob's
        # entire purpose: rebuild drifted incremental state). Any token
        # pre-reduced from verify_logits is stale from here on; consumers
        # must fall back to the stock read of the rebased `logits`. This is
        # the single point where the staleness is created, so it is the
        # single point of invalidation (#315 port — the authored PR carried
        # exactly this bug on both its bonus-row and known-primary paths).
        _batched_target_tokens = None
        _pending_mtp_advance = None
        mtp_history_cache = rebased.committed_mtp_cache
        trace_current_mtp_cache = mtp_history_cache
        target_time += max(
            0.0, rebased.prompt_eval_time_s - rebased.prompt_mtp_history_time_s
        )
        # The rebase replay's MTP-history share stays inside
        # state_rebase_time_s (captured above); draft_time_s is decode-only.

    def maybe_clear_mlx_cache() -> None:
        nonlocal clear_cache_every, clear_cache_live_threshold
        nonlocal clear_cache_tokens_since, clear_cache_observed_tokens
        nonlocal clear_cache_events, clear_cache_time_s
        if clear_cache_every <= 0:
            if (
                clear_cache_live_threshold <= 0
                or clear_cache_live_every <= 0
                or _clear_cache_prompt_tokens + len(tokens)
                < clear_cache_live_threshold
            ):
                return
            # Live total crossed the auto threshold mid-generation: arm the
            # long-context cadence from here on (one-way latch).
            clear_cache_every = clear_cache_live_every
            clear_cache_live_threshold = 0
            clear_cache_observed_tokens = len(tokens)
            return
        current_tokens = len(tokens)
        if current_tokens < clear_cache_observed_tokens:
            clear_cache_observed_tokens = current_tokens
            return
        delta_tokens = current_tokens - clear_cache_observed_tokens
        if delta_tokens <= 0:
            return
        clear_cache_observed_tokens = current_tokens
        clear_cache_tokens_since += delta_tokens
        if clear_cache_tokens_since < clear_cache_every:
            return
        started_clear = time.perf_counter()
        try:
            mx.synchronize()
        except RuntimeError:
            pass
        mx.clear_cache()
        clear_cache_time_s += time.perf_counter() - started_clear
        clear_cache_events += 1
        clear_cache_tokens_since = 0

    def maybe_materialize_trunk_cache() -> None:
        nonlocal trunk_cache_materialize_tokens_since
        nonlocal trunk_cache_materialize_observed_tokens
        nonlocal trunk_cache_materialize_events
        nonlocal trunk_cache_materialize_time_s
        if trunk_cache_materialize_every <= 0:
            return
        current_tokens = len(tokens)
        if current_tokens < trunk_cache_materialize_observed_tokens:
            trunk_cache_materialize_observed_tokens = current_tokens
            return
        delta_tokens = current_tokens - trunk_cache_materialize_observed_tokens
        if delta_tokens <= 0:
            return
        trunk_cache_materialize_observed_tokens = current_tokens
        trunk_cache_materialize_tokens_since += delta_tokens
        if trunk_cache_materialize_tokens_since < trunk_cache_materialize_every:
            return
        arrays = _tree_mx_arrays(cache)
        started_materialize = time.perf_counter()
        if arrays:
            mx.eval(*arrays)
        trunk_cache_materialize_time_s += time.perf_counter() - started_materialize
        trunk_cache_materialize_events += 1
        trunk_cache_materialize_tokens_since = 0

    def maybe_detach_dirty_state(current_tokens: int | None = None) -> None:
        nonlocal dirty_detach_observed_tokens
        nonlocal dirty_detach_events, dirty_detach_time_s
        nonlocal dirty_detach_arrays, dirty_detach_bytes
        if not dirty_detach_enabled_components:
            return
        if current_tokens is None:
            current_tokens = len(tokens)
        if current_tokens < dirty_detach_observed_tokens:
            dirty_detach_observed_tokens = current_tokens
            return
        delta_tokens = current_tokens - dirty_detach_observed_tokens
        if delta_tokens <= 0:
            return
        dirty_detach_observed_tokens = current_tokens
        due_components: set[str] = set()
        for component in dirty_detach_enabled_components:
            dirty_detach_tokens_since[component] += delta_tokens
            cadence = dirty_detach_cadences[component]
            if cadence > 0 and dirty_detach_tokens_since[component] >= cadence:
                due_components.add(component)
                dirty_detach_tokens_since[component] = 0
        if not due_components:
            return
        started_detach = time.perf_counter()
        stats = detach_cache_state(
            cache,
            components=due_components,
            mode=dirty_detach_mode,
        )
        dirty_detach_time_s += time.perf_counter() - started_detach
        if int(stats.get("arrays", 0)) <= 0:
            return
        dirty_detach_events += 1
        dirty_detach_arrays += int(stats.get("arrays", 0))
        dirty_detach_bytes += int(stats.get("bytes", 0))

    def capture_commit_detach_due(current_tokens: int) -> set[str]:
        nonlocal capture_commit_detach_observed_tokens
        if not capture_commit_detach_enabled_components:
            return set()
        if current_tokens < capture_commit_detach_observed_tokens:
            capture_commit_detach_observed_tokens = current_tokens
            return set()
        delta_tokens = current_tokens - capture_commit_detach_observed_tokens
        if delta_tokens <= 0:
            return set()
        capture_commit_detach_observed_tokens = current_tokens
        due_components: set[str] = set()
        for component in capture_commit_detach_enabled_components:
            capture_commit_detach_tokens_since[component] += delta_tokens
            cadence = capture_commit_detach_cadences[component]
            if cadence > 0 and capture_commit_detach_tokens_since[component] >= cadence:
                due_components.add(component)
                capture_commit_detach_tokens_since[component] = 0
        return due_components

    def detach_capture_committed_state(current_tokens: int) -> None:
        nonlocal capture_commit_detach_events, capture_commit_detach_time_s
        nonlocal capture_commit_detach_arrays, capture_commit_detach_bytes
        due_components = capture_commit_detach_due(current_tokens)
        if not due_components:
            return
        started_detach = time.perf_counter()
        stats = detach_cache_state(
            cache,
            components=due_components,
            mode=capture_commit_detach_mode,
        )
        capture_commit_detach_time_s += time.perf_counter() - started_detach
        if int(stats.get("arrays", 0)) <= 0:
            return
        capture_commit_detach_events += 1
        capture_commit_detach_arrays += int(stats.get("arrays", 0))
        capture_commit_detach_bytes += int(stats.get("bytes", 0))

    def trace_totals() -> dict[str, Any]:
        return {
            "generated_tokens": len(tokens),
            "accepted_drafts": accepted,
            "rejected_drafts": rejected,
            "drafted_tokens": drafted,
            "verify_calls": verify_calls,
            "correction_tokens": correction_tokens,
            "bonus_tokens": bonus_tokens,
            "verify_time_s": verify_time,
            "verify_forward_time_s": verify_forward_time,
            "verify_eval_time_s": verify_eval_time,
            "verify_logits_eval_time_s": verify_logits_eval_time,
            "verify_hidden_eval_time_s": verify_hidden_eval_time,
            "verify_joint_eval_time_s": verify_joint_eval_time,
            "verify_target_distribution_time_s": verify_target_distribution_time,
            "target_distribution_materialized_rows": target_distribution_materialized_rows,
            "target_distribution_materialized_windows": target_distribution_materialized_windows,
            "lazy_bonus_verify_calls": lazy_bonus_verify_calls,
            "lazy_bonus_commit_time_s": lazy_bonus_commit_time,
            "verify_eval_unattributed_time_s": verify_eval_unattributed_time,
            "draft_time_s": draft_time,
            "accept_time_s": accept_time,
            "repair_time_s": repair_time,
            "commit_time_s": commit_time,
            "capture_commit_time_s": capture_commit_time,
            "snapshot_time_s": snapshot_time,
            "bonus_time_s": bonus_time,
            "verify_output_nbytes": trace_verify_output_nbytes,
            "draft_output_nbytes": trace_draft_output_nbytes,
            "mtp_history_append_nbytes": trace_mtp_history_append_nbytes,
            "clear_cache_events": clear_cache_events,
            "clear_cache_time_s": clear_cache_time_s,
            "trunk_cache_materialize_events": trunk_cache_materialize_events,
            "trunk_cache_materialize_time_s": trunk_cache_materialize_time_s,
            "dirty_detach_events": dirty_detach_events,
            "dirty_detach_time_s": dirty_detach_time_s,
            "dirty_detach_arrays": dirty_detach_arrays,
            "dirty_detach_bytes": dirty_detach_bytes,
            "live_output_detach_events": live_output_detach_events,
            "live_output_detach_time_s": live_output_detach_time_s,
            "live_output_detach_arrays": live_output_detach_arrays,
            "live_output_detach_bytes": live_output_detach_bytes,
            "state_rebase_events": state_rebase_events,
            "state_rebase_time_s": state_rebase_time_s,
            "state_root_eval_events": state_root_eval_events,
            "state_root_eval_time_s": state_root_eval_time_s,
            "state_root_eval_arrays": state_root_eval_arrays,
            "capture_commit_detach_events": capture_commit_detach_events,
            "capture_commit_detach_time_s": capture_commit_detach_time_s,
            "capture_commit_detach_arrays": capture_commit_detach_arrays,
            "capture_commit_detach_bytes": capture_commit_detach_bytes,
            "trace_accounting_time_s": trace_accounting_time_s,
            "accepted_by_depth": list(accepted_by_depth),
            "drafted_by_depth": list(drafted_by_depth),
            "verify_route": (compiled_verify_bank.last_dispatch_route()
                             if compiled_verify_bank is not None else None),
            "compiled_verify_calls": (compiled_verify_bank.stats["compiled_calls"]
                                      if compiled_verify_bank is not None else None),
            "eager_verify_calls": (compiled_verify_bank.stats["fallback_calls"]
                                   if compiled_verify_bank is not None else None),
            "accept_probability_sum_by_depth": list(accept_probability_sum_by_depth),
            "draft_confidence_width_stops": draft_confidence_width_stops,
            "draft_confidence_sum_by_depth": list(draft_confidence_sum_by_depth),
            "draft_confidence_count_by_depth": list(draft_confidence_count_by_depth),
            "draft_confidence_accepted_sum_by_depth": list(
                draft_confidence_accepted_sum_by_depth
            ),
            "draft_confidence_accepted_count_by_depth": list(
                draft_confidence_accepted_count_by_depth
            ),
            "draft_confidence_rejected_sum_by_depth": list(
                draft_confidence_rejected_sum_by_depth
            ),
            "draft_confidence_rejected_count_by_depth": list(
                draft_confidence_rejected_count_by_depth
            ),
            "draft_confidence_accepted_hist_flat": list(
                draft_confidence_accepted_hist_flat
            ),
            "draft_confidence_rejected_hist_flat": list(
                draft_confidence_rejected_hist_flat
            ),
        }

    def emit_trace(*, force: bool = False, final: bool = False) -> None:
        trace.maybe_emit(
            force=force,
            final=final,
            totals=trace_totals(),
            cache=cache,
            mtp_cache=trace_current_mtp_cache,
            mtp_history_materialize_every=mtp_history_materialize_every,
            mtp_history_materialize_events=mtp_history_materialize_events,
        )

    def emit_new_tokens() -> None:
        nonlocal streamed_token_count
        # Emit FIRST, housekeeping after (2026-08-18): the trunk-cache
        # materialize and mx cache clear can block on an mx.synchronize
        # barrier for hundreds of ms (the clear auto-arms at >=16k-token
        # contexts). Running them before the callback held freshly
        # committed tokens off the wire for the barrier's full duration —
        # production and delivery frozen together. The finally keeps the
        # housekeeping cadence identical on every call path.
        try:
            if token_callback is None or streamed_token_count >= len(tokens):
                return
            # F35 → 2.8.3: armed streams stop at the holdback limit only while
            # a loop is forming, so a repetition trim can never chase bytes
            # already on the wire; non-looping and disarmed streams keep the
            # historical limit len(tokens), byte for byte.
            limit = (
                _stream_gate.emit_limit(tokens)
                if _stream_gate.window > 0
                else len(tokens)
            )
            if limit <= streamed_token_count:
                return
            new_tokens = [
                int(token)
                for token in tokens[streamed_token_count:limit]
                if not _is_stop(int(token), stop_token_ids)
            ]
            streamed_token_count = limit
            if new_tokens:
                token_callback(new_tokens)
        finally:
            maybe_materialize_trunk_cache()
            maybe_clear_mlx_cache()

    if exact_a3b_target_prefix:
        if _compiled_verify_mode != "on":
            raise RuntimeError(
                "exact A3B compiled target-prefix requires compiled verify mode 'on'"
            )
        a3b_target_prefix_route = install_a3b_k1_target_prefix_route(
            rt,
            cache,
            factory=exact_a3b_target_prefix_factory,
            max_tokens=max_tokens,
            prompt_tokens=len(prompt_ids),
            verify_strategy=verify_strategy,
            speculative_depth=speculative_depth,
            requested_speculative_depth=requested_speculative_depth,
            verify_core=verify_core_backend,
            hidden_variant=base_hidden_variant,
            state_rebase_every=state_rebase_every,
            require_request_preflight=bool(
                getattr(rt, "a3b_whole_moe_installed", False)
            ),
        )

    step = 0
    # ---- context-copy (prompt-lookup) drafting: always on (kill switch
    # MTPLX_CONTEXT_COPY=0); any temperature, no repetition penalties, on
    # capture-commit verify strategies ----
    from .context_copy import (JoinedTokens as _JoinedTokens,
                               block_for_ext,
                               give_back_prompt_ngram_index,
                               take_prompt_ngram_index,
                               context_copy_batched_enabled,
                               context_copy_block_k,
                               context_copy_enabled, context_copy_min_ext,
                               context_copy_ng_max, context_copy_ng_min,
                               context_copy_probation_k,
                               ladder_widths as _ccopy_ladder_widths,
                               context_copy_target_prefix_enabled)
    # Temperature is supported through the same probability-ratio acceptance
    # as the MTP path: the copy block is a point-mass proposal, so a copied
    # token is accepted with the target's own shaped probability and a
    # rejection samples the residual — the output law is exactly the target
    # sampling distribution at any temperature (no greedy shortcut).
    #
    # Copy rounds normally require a capture-commit verify strategy.  The opt-in
    # MTPLX_CONTEXT_COPY_TARGET_PREFIX flag also enables the target_prefix
    # lane-takeover, where context-copy is a DRAFT SOURCE (streaks feed the
    # depth-1 draft; block rounds stay capture_commit-only -- their T+1-row
    # forwards are not AR-exact).  With whole-MoE installed the compiled
    # route is kept and the flag is inert, recorded via disabled_reason.
    _ccopy_capture_lane = verify_strategy in {"capture_commit", "graphbank_capture_commit"}
    _ccopy_tp_requested = (
        context_copy_target_prefix_enabled() and verify_strategy == "target_prefix"
    )
    _ccopy_whole_moe_conflict = _ccopy_tp_requested and bool(
        getattr(rt, "a3b_whole_moe_installed", False)
    )
    # Batched-lane block rounds (2026-08-28): the copy mechanic for the
    # qwen4_exp family. Partial accepts commit through the family
    # capture-commit when the model carries it (the lane's live path), and
    # otherwise through the pre-verify snapshot rollback + re-forward — so a
    # snapshot is required either way and the lane is gated on being able to
    # take one.
    _ccopy_batched_lane = (
        verify_strategy == "batched"
        and context_copy_batched_enabled()
        and rt.mtp_enabled
    )
    ccopy_active = (
        context_copy_enabled()
        and not _penalties_active
        and (
            _ccopy_capture_lane
            or _ccopy_batched_lane
            or (_ccopy_tp_requested and not _ccopy_whole_moe_conflict)
        )
    )
    ccopy_rounds = ccopy_drafted = ccopy_accepted = 0
    copy_bank_enabled = _env_truthy("MTPLX_CCOPY_BANK_ROUTE")
    if ccopy_active and _ccopy_capture_lane and "MTPLX_CCOPY_BANK_ROUTE" not in os.environ:
        copy_bank_enabled = routed_verify or bool(getattr(rt, "dense_verify_default", False))
    ccopy_probes = ccopy_blocks_accepted = ccopy_suspensions = 0
    ccopy_capacity_growths = 0
    ccopy_disabled_reason = None
    if _ccopy_whole_moe_conflict:
        # Requested the target_prefix takeover but whole-MoE is installed:
        # whole-MoE requires the compiled route, whose device-draft contract
        # excludes draft substitution.  The compiled route is kept.
        ccopy_disabled_reason = "whole_moe_keeps_compiled_route"
    ccopy_ema, ccopy_seen, ccopy_suspend_until = 0.5, 0, 0
    ccopy_backoff = 64   # doubles on each suspension (self-repetitive novel text would
                         # otherwise re-trigger copy rounds after every backoff and pay
                         # the probe cost recurrently); a paying round resets it.
    # Draft-source streak state (target_prefix takeover lane): the copy match
    # feeds the depth-1 DRAFT instead of a block round, so every forward stays
    # on the lane's proven 2-row verify geometry -- bit-exact by construction.
    # _cc_src_idx = next prompt index the streak proposes; the streak advances
    # by diffing committed tokens against the prompt continuation and breaks on
    # the first mismatch (covers accept, bonus, and correction paths without
    # touching the accept machinery).
    _cc_src_idx: int | None = None
    _cc_src_check_from = 0
    _cc_streak_drafted = 0
    _cc_streak_accepted = 0
    _cc_streak_outstanding = 0  # substituted drafts not yet seen by the sync
    ccopy_index = None
    ccopy_k = context_copy_block_k()
    ccopy_probation_k = min(ccopy_k, context_copy_probation_k())
    ccopy_min_ext = context_copy_min_ext()
    _cc_gate = None  # cost gate for copy rounds (mtplx/copy_gate.py); None unless MTPLX_CONTEXT_COPY_GATE is set
    if ccopy_active and (os.environ.get("MTPLX_CONTEXT_COPY_GATE") or ""):  # _cc_gate
        from . import copy_gate as _cc_gate_module
        _cc_gate = _cc_gate_module.for_request()
    ccopy_ng_min = context_copy_ng_min()
    ccopy_ng_max = context_copy_ng_max()
    # Bank-route v2: one-time (per generation) opt-in extended-window prewarm
    # trigger; see the block-round dispatch site.
    _cc_bank_prewarmed = False
    ccopy_index_prompt: tuple = ()
    _ccopy_index_reused = 0
    if ccopy_active:
        # Prompt-lookup semantics: the index covers the PROMPT only. Matches into
        # the model's own generated text (self-repetition) tend to have weak
        # continuation predictiveness and can cost more to verify than they commit,
        # while grounded re-emission matches into the prompt (see the PR benchmarks).
        # A conversation's next turn extends this index instead of rebuilding it
        # over the whole prompt before its first token (the same index either way).
        ccopy_index, ccopy_index_prompt, _ccopy_index_reused = take_prompt_ngram_index(
            prompt_ids, ccopy_ng_min, ccopy_ng_max
        )
    wants_policy_metrics = bool(
        getattr(adaptive_policy, "wants_draft_metrics", False)
    )
    combine_greedy_draft_read = _can_combine_greedy_draft_read(
        draft_sampler,
        confidence_metrics_required=(
            draft_margin_threshold is not None or wants_policy_metrics
        ),
        adaptive_width_policy=adaptive_width_policy,
        target_prefix_route=a3b_target_prefix_route,
        correction_cache_enabled=(
            online_correction_cache or prompt_correction_cache
        ),
        adapter_ensemble_q=adapter_ensemble_q,
        mtp_topk_reranker=mtp_topk_reranker,
    )
    # Close the pre-first-token setup span here: everything from the
    # restore/prefill return to this point (prompt-prefix bank commit,
    # graphbank/policy/sampler construction) is setup wall time that
    # decode_elapsed_s contains but the per-round timers never see.
    pre_first_token_setup_s = time.perf_counter() - pre_first_token_setup_started
    decode_loop_entered_s = time.perf_counter()
    first_primary_sample_time_s = 0.0
    first_round_snapshot: dict[str, object] | None = None
    # Cost-model depth policy: cycle wall-time measured by the loop itself
    # (first observe gets the span since loop entry, later ones the span
    # since the previous observe) — real cycle cost, not inter-request gaps.
    _policy_cycle_started = time.perf_counter()
    if isinstance(adaptive_policy, ExpectedValueDepthPolicy):
        adaptive_policy.accepts_verify_cost = bool(
            qwen4_fixed_m4_compiled_verify
            and os.environ.get("MTPLX_ADAPTIVE_VERIFY_COST_FEEDBACK", "1") != "0"
        )
    # Long-context fence for the trio defaults (#313/#315c1/#318): decided
    # once per request from the prompt length, stamped through to graphbank
    # for the paged-offsets read. Receipts in _trio_max_context's docstring.
    _trio_fence = _trio_max_context()
    _trio_context_ok = _trio_fence <= 0 or len(prompt_ids) < _trio_fence
    set_paged_offsets_context_ok(_trio_context_ok)
    # Greedy-chain eligibility (#313 port), PRE-BOUND: every term here is
    # request-invariant, so it is decided once — the decode loop's prebound-
    # policy-surface contract (test_decode_loop_uses_prebound_policy_surfaces)
    # and one boolean per cycle instead of ~20 reads. Per-cycle terms
    # (used_device_core, cycle_depth, _cc_draft_source_token, _steer_active —
    # guards can arm mid-generation) stay in the loop.
    _greedy_chain_eligible = (
        _trio_context_ok
        and draft_sampler.temperature <= 0
        and sampler.temperature <= 0
        and a3b_target_prefix_route is None
        and constraint is None
        and draft_margin_threshold is None
        # Leg-2b width gating is a per-depth host check — structurally
        # incompatible with the one-sync chain; an explicitly set threshold
        # must win over the default lane (dead-switch scar, #314).
        and _draft_conf_width_threshold is None
        and (adaptive_policy is None or not getattr(adaptive_policy, "wants_draft_metrics", True))
        and adaptive_width_policy is None
        and mtp_corrector is None
        and mtp_topk_reranker is None
        and not adapter_ensemble_q
        and not online_hidden_enabled
        and not online_correction_cache
        and not prompt_correction_cache
        and not target_prefix_verify
        and not _penalties_active
        and mtp_cache_policy == "persistent"
        and _mtp_history_uses_committed_cache(mtp_history_policy)
        and _env_enabled_default_on("MTPLX_GREEDY_DRAFT_CHAIN")
    )
    # Acceptance-EMA adaptive draft temperature (MTPLX_ADAPTIVE_DTEMP,
    # default off) — HYPER-PLAN §15 ship shape for the register-dependent
    # dtemp-0.85 lever. PRE-BOUND like the greedy chain above: activation is
    # decided once per request from request-invariant terms; only the
    # temperature VALUE moves per round (exact for any q — the probability-
    # ratio acceptance derives p and q independently). The blocker list is
    # the plain product draft lane: every excluded lane either bakes the
    # draft temperature into a compiled core (device/device-d2 — rebuild
    # signature does not cover the sampler), drafts greedily (chain,
    # coupling, margin threshold, adaptive-width d1/d2), replaces the
    # sampled proposal (ensemble, reranker), or clamps acceptance so the
    # pos-1 observable is invalid (constraints, target-prefix verify).
    # Receipts + schedule: mtplx/adaptive_dtemp.py docstring.
    _dtemp_blockers: list[str] = []
    if draft_sampler.temperature <= 0:
        _dtemp_blockers.append("greedy_draft")
    if sampler.temperature <= 0:
        _dtemp_blockers.append("greedy_target")
    if draft_core != "stock":
        _dtemp_blockers.append(f"draft_core:{draft_core}")
    if adaptive_width_policy is not None:
        _dtemp_blockers.append("adaptive_width_policy")
    if draft_margin_threshold is not None:
        _dtemp_blockers.append("draft_margin_threshold")
    if target_prefix_verify or a3b_target_prefix_route is not None:
        _dtemp_blockers.append("target_prefix_verify")
    if constraint is not None:
        _dtemp_blockers.append("constraint")
    if adapter_ensemble_q:
        _dtemp_blockers.append("adapter_ensemble")
    if mtp_topk_reranker is not None:
        _dtemp_blockers.append("topk_reranker")
    _dtemp_controller, _dtemp_telemetry = build_adaptive_dtemp_controller(
        base_temperature=float(draft_sampler.temperature),
        blockers=_dtemp_blockers,
    )
    # Family layer-owned capture-commit (qwen4_exp): the model retains its
    # GDN recurrence rows during the verify forward and commits a rejected
    # window by replaying only those recurrences — no trunk re-forward, no
    # full-cache restore. Env-gated while receipts accumulate.
    family_capture_commit_active = (
        _family_capture_commit_enabled()
        and callable(getattr(rt.model, "commit_verified_window", None))
        and callable(getattr(rt.model, "verify_capture_scope", None))
    )
    # Copy windows on the fixed-M4 lane (on; MTPLX_FIXED_M4_COPY_WINDOWS=0 is
    # the rollback): the batched lane's full-length copy widths, replayed on
    # the installed fixed-M4 bank by the native executor once it has the
    # window's program, the eager forward until then
    # (graphbank.replay_fixed_m4_copy_window).
    # A partial accept must commit through the family capture-commit, which
    # reads the captures the replay installs. Empty otherwise, and then every
    # copy round runs the eager forward exactly as before.
    _cb_compiled_widths = (
        _ccopy_ladder_widths((ccopy_k, ccopy_probation_k))
        if (
            ccopy_active
            and _ccopy_batched_lane
            and family_capture_commit_active
            and qwen4_fixed_m4_compiled_verify
            and compiled_verify_bank is not None
            and fixed_m4_copy_windows_enabled()
        )
        else frozenset()
    )
    # Phase-3 QSA/MTP staging stays explicitly dark until the fused selector
    # and compiled indexer pass their deferred model/MTP gates.  The disabled
    # branch below preserves v2.10's original rollback/reappend behavior.
    qsa_mtp_precompute_active = qsa_mtp_precompute_enabled()
    # MTPLX_QWEN4_DRAFT_K20_PRESCATTER (default off).  Claimed ONCE, here,
    # after every request-invariant term it refuses on already exists.  The
    # claim arms the FR-Spec head's compact-row stash and raises on an
    # unsupported request instead of falling back, so the receipt below can
    # only say `installed: True` when the pre-scatter selector really ran.
    # The PR's float32 d3 and device K20 routes do not exist on this tree, so
    # both are passed as absent.
    _draft_k20_prescatter_plan = None
    _draft_k20_prescatter_receipt: dict[str, object] = {"installed": False}
    if _QWEN4_DRAFT_K20_PRESCATTER:
        _draft_k20_prescatter_plan = _qwen4_draft_k20_prescatter_claim(
            rt,
            greedy_chain_enabled=_greedy_chain_eligible,
            receipt=_draft_k20_prescatter_receipt,
            draft_sampler=draft_sampler,
            draft_core=draft_core,
            target_prefix_verify=target_prefix_verify,
            a3b_target_prefix_route=a3b_target_prefix_route,
            pr391_route=None,
            device_k20_route=None,
            frspec_legacy_ids=_frspec_legacy_ids,
            adaptive_width_policy=adaptive_width_policy,
            combine_greedy_draft_read=combine_greedy_draft_read,
            draft_confidence_needed=_draft_conf_needed,
            draft_margin_threshold=draft_margin_threshold,
            wants_policy_metrics=wants_policy_metrics,
            correction_cache_enabled=bool(
                online_correction_cache or prompt_correction_cache
            ),
            adapter_ensemble_q=adapter_ensemble_q,
            mtp_topk_reranker=mtp_topk_reranker,
            # The relaxed-tie draft reader is installed only for sampled
            # drafts (temperature > 0 with a top-k), the same condition the
            # cycle reader above resolves on; a greedy request under the
            # family default MTPLX_QWEN4_RELAXED_DRAFT_TIES=1 runs the stock
            # reader and can take the compact-row read (2026-09-03 W1: the
            # runtime flag alone declined every request).
            relaxed_draft_ties=bool(
                getattr(rt, "qwen4_relaxed_draft_ties", False)
            )
            and draft_sampler.temperature > 0
            and int(draft_sampler.top_k) > 0,
            penalties_active=_penalties_active,
            steer_active=bool(loop_guard) or thinking_guard is not None,
        )
        if _draft_k20_prescatter_plan is not None:
            _draft_k20_prescatter_receipt = _draft_k20_prescatter_plan.to_dict()
    # MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN: claimed once, from request-invariant
    # terms only (the per-cycle ones stay in the loop, as for the greedy
    # chain).  Every blocker is a routing answer: the stock serial reader runs.
    _sampled_chain_plan = None
    _sampled_chain_status = "off"
    _sampled_chain_rounds = 0
    _sampled_chain_cuts = 0
    _sampled_chain_gate = None
    _sampled_chain_gate_table = None
    _qwen4_draft_prog_enabled = _qwen4_draft_program.enabled()
    _qwen4_draft_prog_cache: dict[tuple[int, int], Any] = {}
    _qwen4_mtp_adv_prog = _qwen4_mtp_advance.for_runtime(rt)
    _pending_mtp_advance: _qwen4_mtp_advance.PendingMtpAdvance | None = None
    _round_reads_before = _round_reads_totals()
    if _qwen4_sampled_chain.is_enabled(
        default=bool(
            getattr(rt, "sampled_draft_chain_default", False)
            or _qwen4_draft_prog_enabled
        )
    ):
        _sampled_chain_blockers = [
            _sc_name
            for _sc_name, _sc_blocked in (
                ("greedy_draft", draft_sampler.temperature <= 0),
                ("greedy_target", sampler.temperature <= 0),
                ("draft_core", draft_core != "stock"),
                (
                    "target_prefix_verify",
                    a3b_target_prefix_route is not None or target_prefix_verify,
                ),
                ("constraint", constraint is not None),
                ("draft_margin_threshold", draft_margin_threshold is not None),
                (
                    "draft_confidence",
                    _draft_conf_needed or _draft_conf_width_threshold is not None,
                ),
                ("policy_metrics", bool(wants_policy_metrics)),
                (
                    "adaptive_policy",
                    adaptive_policy is not None
                    and bool(getattr(adaptive_policy, "wants_draft_metrics", True)),
                ),
                ("adaptive_width_policy", adaptive_width_policy is not None),
                ("adaptive_dtemp", _dtemp_controller is not None),
                ("mtp_corrector", mtp_corrector is not None),
                ("topk_reranker", mtp_topk_reranker is not None),
                ("adapter_ensemble", bool(adapter_ensemble_q)),
                ("online_hidden", bool(online_hidden_enabled)),
                (
                    "correction_cache",
                    bool(online_correction_cache or prompt_correction_cache),
                ),
                ("penalties", bool(_penalties_active)),
                ("combined_greedy_read", bool(combine_greedy_draft_read)),
                ("mtp_cache_policy", mtp_cache_policy != "persistent"),
                (
                    "mtp_history_policy",
                    not _mtp_history_uses_committed_cache(mtp_history_policy),
                ),
                ("k20_prescatter_owns_read", _draft_k20_prescatter_plan is not None),
            )
            if _sc_blocked
        ]
        if _sampled_chain_blockers:
            _sampled_chain_status = "declined:" + ",".join(_sampled_chain_blockers)
            if (getattr(rt, "routed_moe_lane", False) and sampler.temperature > 0
                    and draft_sampler.temperature > 0):
                from .kernels import launch_cuts
                launch_cuts.declined("sampled_draft_chain", "request: " + ",".join(_sampled_chain_blockers))
        else:
            with _unwrap_c2f_full_head_scope(rt):
                _sampled_chain_plan, _sc_reason = _qwen4_sampled_chain.claim(
                    rt, draft_sampler
                )
            if (
                _sampled_chain_plan is None
                and _sc_reason == "no_frspec_head"
                and _qwen4_draft_prog_enabled
                and int(draft_sampler.top_k) > 0
            ):
                _dp_probe = _qwen4_draft_program.for_request(
                    rt,
                    depth=max(1, int(speculative_depth)),
                    draft_sampler=draft_sampler,
                )
                if _dp_probe is not None and _dp_probe._verify_plan is not None:
                    _sampled_chain_plan = _dp_probe._verify_plan
                    _sc_reason = None
                    _qwen4_draft_prog_cache[
                        (max(1, int(speculative_depth)), id(_sampled_chain_plan))
                    ] = _dp_probe
            _sampled_chain_status = (
                "installed" if _sampled_chain_plan is not None else f"declined:{_sc_reason}"
            )
            if _sampled_chain_plan is None and getattr(rt, "routed_moe_lane", False):
                from .kernels import launch_cuts
                launch_cuts.declined("sampled_draft_chain", "request: " + str(_sc_reason))
            if _sampled_chain_plan is not None:
                _sampled_chain_gate = _qwen4_sampled_chain.depth_gate()
                if _sampled_chain_gate is not None:
                    _sampled_chain_gate_table = _qwen4_sampled_chain.DepthGateTable(
                        _sampled_chain_gate, speculative_depth
                    )
    # MTPLX_DRAFT_SHORTLIST (class B, off by default): the chain's draft steps
    # propose from the request's shortlist of the vocabulary once it holds
    # enough ids (mtplx/draft_shortlist.py). None unless the switch is set.
    _draft_shortlist_state = _draft_shortlist.open_for(rt, _sampled_chain_plan, prompt_ids)
    # The compact proposal table holds a third of the tokens of Chinese,
    # Japanese or Russian text: a request whose committed tokens keep falling
    # outside it drafts from the full head until they stop doing so
    # (mtplx/compact_vocab_guard.py; class B, exact either way). The lanes that
    # read the table's rows by themselves (shortlist, pre-scatter) keep it.
    _vocab_guard = (
        _compact_vocab_guard.open_for(rt)
        if _draft_shortlist_state is None and _draft_k20_prescatter_plan is None
        else None
    )
    if _vocab_guard is None:
        _compact_vocab_guard.clear()
    else:
        _vocab_guard.seed(prompt_ids)
    _vocab_guard_applied_full = False
    _sampled_chain_compact_plan = _sampled_chain_plan
    _sampled_chain_full_plan = None
    _sampled_chain_full_reason: str | None = None
    # The draft step as one compiled program with its own read
    # (mtplx/draft_program.py): the stock serial draft of a sampled request,
    # nothing that reads or changes the draft another way. None leaves every
    # draft step on the eager path; the reason is in the request record.
    _draft_program_admission: dict[str, object] = {}
    _draft_program_before = _draft_program.report()
    _draft_site_base = (
        _draft_program.draft_site(rt).snapshot()
        if _draft_program.enabled() and _draft_program.native_enabled()
        else None
    )
    _draft_program_blockers = [
        _dp_name
        for _dp_name, _dp_blocked in (
            ("greedy", sampler.temperature <= 0 or draft_sampler.temperature <= 0),
            ("draft_core", draft_core != "stock"),
            ("target_prefix", a3b_target_prefix_route is not None or target_prefix_verify),
            # An image request is served when the dense position route took
            # it (its draft rotates at the history offset plus the request's
            # delta, an input of the program); any other image request keeps
            # the eager step.
            (
                "image_request_not_dense",
                vision_splice is not None
                and not (_dense_mrope_request is not None and _dense_admitted),
            ),
            ("draft_margin_threshold", draft_margin_threshold is not None),
            ("draft_confidence", _draft_conf_needed or _draft_conf_width_threshold is not None),
            ("adaptive_width_policy", adaptive_width_policy is not None),
            ("adaptive_dtemp", _dtemp_controller is not None),
            ("mtp_corrector", mtp_corrector is not None),
            ("topk_reranker", mtp_topk_reranker is not None),
            ("adapter_ensemble", bool(adapter_ensemble_q)),
            ("mtp_adapters", getattr(rt, "mtp_adapter_path", None) is not None),
            ("online_hidden", bool(online_hidden_enabled)),
            ("correction_cache", bool(online_correction_cache or prompt_correction_cache)),
            ("frspec_legacy", _frspec_legacy_ids is not None),
            ("relaxed_draft_ties", bool(getattr(rt, "qwen4_relaxed_draft_ties", False))),
            ("k20_prescatter", _draft_k20_prescatter_plan is not None),
            ("sampled_chain", _sampled_chain_plan is not None),
            ("mtp_cache_policy", mtp_cache_policy != "persistent"),
            ("mtp_history_policy", not _mtp_history_uses_committed_cache(mtp_history_policy)),
            ("mtp_position_mode", mtp_position_mode != "cache"),
            ("draft_replay", draft_replay.recording() and not draft_replay.one_row()),
        )
        if _dp_blocked
    ]
    if _draft_program_blockers:
        _draft_program_admission["reason"] = "declined:" + ",".join(_draft_program_blockers)
        draft_program = None
    else:
        with _unwrap_c2f_full_head_scope(rt):
            draft_program = _draft_program.for_request(
                rt,
                sampler=sampler,
                draft_sampler=draft_sampler,
                hidden_variant=mtp_hidden_variant,
                why_not=_draft_program_admission,
            )
    # Whole rounds as one program (MTPLX_ROUND_PROGRAM=1; mtplx/round_program.py):
    # Wave 3A-1 eliminates the legacy decline blockers (dynamic depth/width &
    # max_tokens tail clamp, image rope_delta, mtp_position_mode, coarse-to-fine
    # draft head, omit/lazy bonus, draft_program/device-d2 superseding).
    _round_coverage = _round_program.RoundCoverageTracker()
    _v3_coordinator = _round_program.v3_round_coordinator()

    from .draft_lookup_chain import (
        ADAPTIVE_DEPTH_DEFAULT as _V3_ADAPTIVE_DEPTH_DEFAULT,
        DEFAULT_FIXED_DEPTH as _V3_LOOKUP_FIXED_DEPTH,
        DEFAULT_MAX_DRAFT_LEN as _V3_LOOKUP_MAX_DRAFT_LEN,
        LookupChainSlot as _V3LookupChainSlot,
    )
    from .engine.contracts import (
        ProposalSource as _V3ProposalSource,
        RngCounter as _V3RngCounter,
        RoundSlotInput as _V3RoundSlotInput,
    )
    from .engine.v3_verifier import (
        SpeculativeTree as _V3SpeculativeTree,
        V3SpeculativeVerifier as _V3SpeculativeVerifier,
        select_proposal_strategy as _v3_select_proposal_strategy,
    )

    _v3_relaxed_policy = (
        _smode_session.build_relaxed_policy() if _smode_session is not None else None
    )
    _v3_verifier = _V3SpeculativeVerifier(
        compute_mode=_resolved_compute_mode,
        relaxed_policy=_v3_relaxed_policy,
    )
    _v3_verifier_stats: dict[str, Any] = {
        "rounds": 0,
        "relaxed_enabled": bool(_v3_relaxed_policy is not None and _v3_relaxed_policy.enabled),
        "relaxed_accepts": 0,
        "exact_accepts": 0,
        "total_kl_nats": 0.0,
        "max_round_kl_nats": 0.0,
        "max_round_tv": 0.0,
        "kl_budget_clamps": 0,
        "kl_fallback_rounds": 0,
        "fp64_confirmations": 0,
        "proposal_sources": Counter(),
    }

    def _record_v3_verify_telemetry(v3_res: Any, *, source_name: str) -> None:
        _v3_verifier_stats["rounds"] += 1
        _v3_verifier_stats["proposal_sources"][str(source_name)] += 1
        _v3_verifier_stats["fp64_confirmations"] += int(getattr(v3_res, "fp64_confirmations", 0))
        rr = getattr(v3_res, "relaxed_receipt", None)
        if rr is not None and rr.policy_active:
            _v3_verifier_stats["relaxed_accepts"] += int(rr.relaxed_accepts)
            _v3_verifier_stats["exact_accepts"] += int(rr.exact_accepts)
            _v3_verifier_stats["total_kl_nats"] += float(rr.measured_kl_nats)
            _v3_verifier_stats["max_round_kl_nats"] = max(
                float(_v3_verifier_stats["max_round_kl_nats"]),
                float(rr.measured_kl_nats),
            )
            _v3_verifier_stats["max_round_tv"] = max(
                float(_v3_verifier_stats["max_round_tv"]),
                float(rr.mean_tv_distance),
            )
            _v3_verifier_stats["kl_budget_clamps"] += int(rr.kl_budget_clamps)
            if int(rr.kl_budget_clamps) > 0:
                _v3_verifier_stats["kl_fallback_rounds"] += 1

    _bank_native_seen_init = [False]
    _bank_native_seen = [0]
    _bank_fallback_seen: list[dict[str, int]] = [{}]

    def _record_bank_round_coverage(
        *,
        route: str,
        used_bank: bool,
        proposal_source: str = "mtp",
        grammar_masked_native: bool = False,
        tree_commit_native: bool = False,
    ) -> None:
        if used_bank and compiled_verify_bank is not None:
            ns = getattr(compiled_verify_bank, "_native_site", None)
            is_native = bool(getattr(compiled_verify_bank, "_native_last", False))
            delta_reason: str | None = None
            if ns is not None:
                if not _bank_native_seen_init[0]:
                    base_snap = getattr(compiled_verify_bank, "_native_base", None) or {}
                    _bank_native_seen[0] = int(base_snap.get("native", 0))
                    _bank_fallback_seen[0] = {
                        str(k): int(v) for k, v in (base_snap.get("fallback") or {}).items()
                    }
                    _bank_native_seen_init[0] = True
                cur_native = int(ns.counters.get("native", 0))
                if cur_native > _bank_native_seen[0]:
                    is_native = True
                _bank_native_seen[0] = cur_native
                cur_fb = ns.counters.get("fallback") or {}
                if not is_native:
                    for fb_k, fb_v in cur_fb.items():
                        if int(fb_v) > int(_bank_fallback_seen[0].get(str(fb_k), 0)):
                            delta_reason = f"native_site:{fb_k}"
                            break
                _bank_fallback_seen[0] = {str(k): int(v) for k, v in cur_fb.items()}
            if is_native:
                _round_coverage.record_round(
                    native=True,
                    route=route,
                    proposal_source=proposal_source,
                    grammar_masked_native=grammar_masked_native,
                    tree_commit_native=tree_commit_native,
                    rope_delta_active=_dense_rope_delta is not None,
                )
            else:
                fb = getattr(compiled_verify_bank, "last_fallback_reason", None)
                ns_dec = getattr(ns, "last_decline", None) if ns is not None else None
                reason = (
                    fb
                    or delta_reason
                    or (f"native_site:{ns_dec}" if ns_dec else f"compiled_mlx:{route}")
                )
                _round_coverage.record_round(
                    native=False,
                    route=route,
                    decline_reason=str(reason),
                    proposal_source=proposal_source,
                    rope_delta_active=_dense_rope_delta is not None,
                )
        else:
            decline = (
                "smode_tiered_rot_kv"
                if (_smode_session is not None and bool(_smode_session.tiered_kv_adapters))
                else f"eager:{route}"
            )
            _round_coverage.record_round(
                native=False,
                route=route,
                decline_reason=decline,
                proposal_source=proposal_source,
                rope_delta_active=_dense_rope_delta is not None,
            )

    # 4-Gram Prompt & Self-Copy Lookup Chain (ON BY DEFAULT — Law 2; Class A lossless!)
    # Fixed depth 3 baseline: ADAPTIVE_DEPTH_DEFAULT remains False.
    _v3_lookup_active = (
        _v3_lookup_chain_enabled(verify_strategy=verify_strategy)
        and a3b_target_prefix_route is None
        and not _penalty_bearing_request
        and not target_prefix_verify
    )
    _v3_lookup_priority = _v3_lookup_chain_priority()
    _lookup_slot: _V3LookupChainSlot | None = None
    _lookup_synced_len = 0
    _lc_ema = 0.5
    _lc_seen = 0
    _lc_backoff = 64
    _lc_suspend_until = 0
    _lc_suspensions = 0
    _lc_rounds = 0
    _lc_drafted = 0
    _lc_accepted = 0
    _lc_prompt_hits = 0
    _lc_self_hits = 0
    _lc_zero_draft_dispatches = 0
    _lc_b5_pre_draw_selections = 0
    _lc_disabled_reason: str | None = None
    if _v3_lookup_active:
        _lc_max_len = max(
            int(_V3_LOOKUP_MAX_DRAFT_LEN),
            min(16, int(ccopy_k) if ccopy_k else int(_V3_LOOKUP_MAX_DRAFT_LEN)),
        )
        _lookup_slot = _V3LookupChainSlot(
            slot_id=session_id if session_id is not None else 0,
            max_draft_len=_lc_max_len,
            fixed_depth=int(_V3_LOOKUP_FIXED_DEPTH),
            allow_self_copy=True,
        )
        _lookup_slot.seed_prompt(prompt_ids)
    else:
        if not _v3_lookup_chain_enabled():
            _lc_disabled_reason = "env_disabled"
        elif a3b_target_prefix_route is not None or target_prefix_verify:
            _lc_disabled_reason = "target_prefix_lane"
        elif _penalty_bearing_request:
            _lc_disabled_reason = "penalties_active"
    _lookup_esc_gate = (
        adaptive_policy.lookup_gate
        if isinstance(adaptive_policy, _adaptive_ev_depth.AdaptiveEVDepthController)
        else (
            _adaptive_ev_depth.LookupEscalationGate()
            if _adaptive_ev_depth.lookup_escalation_enabled()
            else None
        )
    )

    _round_lane = None
    _round_lane_admission: dict[str, Any] = {}
    if _round_program.enabled():
        _round_lane_sampled = sampler.temperature > 0
        _round_lane_blockers = [
            name
            for name, blocked in (
                (
                    "greedy_policy",
                    not _round_lane_sampled
                    and (
                        draft_sampler.temperature > 0
                        or a3b_target_prefix_route is not None
                        or target_prefix_verify
                        or _penalties_active
                        or constraint is not None
                        or draft_margin_threshold is not None
                        or _draft_conf_width_threshold is not None
                        or adaptive_policy is not None
                        or adaptive_width_policy is not None
                        or mtp_corrector is not None
                        or mtp_topk_reranker is not None
                        or adapter_ensemble_q
                        or online_hidden_enabled
                        or online_correction_cache
                        or prompt_correction_cache
                        or mtp_cache_policy != "persistent"
                        or not _mtp_history_uses_committed_cache(mtp_history_policy)
                    ),
                ),
                ("sampled_chain", _round_lane_sampled and _sampled_chain_plan is None),
                (
                    "verify_strategy",
                    verify_strategy not in ("capture_commit", "graphbank_capture_commit"),
                ),
                ("bank", compiled_verify_bank is None or qwen4_fixed_m4_compiled_verify),
                (
                    "context_roped_image_no_delta",
                    _context_roped_request and _dense_rope_delta is None,
                ),
                (
                    "smode_extreme_relaxed",
                    _resolved_compute_mode == _V3ComputeMode.SMODE_EXTREME,
                ),
            )
            if blocked
        ]
        if _round_lane_blockers:
            _round_lane_admission["round_program"] = "declined:" + ",".join(_round_lane_blockers)
            _round_coverage.record_decline("round_lane:" + ",".join(_round_lane_blockers))
        else:
            _round_lane = _round_program.RoundLane.for_request(
                rt,
                compiled_verify_bank,
                why_not=_round_lane_admission,
                hidden_variant=base_hidden_variant,
                draft_variant=mtp_hidden_variant,
                order=rt.contract.concat_order,
                plan=_sampled_chain_plan if _round_lane_sampled else None,
                sampler=sampler if _round_lane_sampled else None,
                read_plan=(
                    getattr(compiled_verify_bank, "_generic_read_plan", None)
                    if _round_lane_sampled
                    else None
                ),
                depth=int(speculative_depth),
                rope_delta=_dense_rope_delta,
                draft_rope_delta=_dense_draft_rope_delta(_dense_mrope_request),
                omit_bonus=_omit_speculative_bonus_enabled(),
                lazy_bonus=_lazy_bonus_verify_enabled(),
            )
            if _round_lane is None and _round_lane_admission.get("round_program"):
                _round_coverage.record_decline(
                    "round_lane:" + str(_round_lane_admission["round_program"])
                )
    # Pre-bind loop-invariant policy & env flags outside the hot decode loop
    # (zero per-round os.environ reads; keeps prebound policy surface clean).
    _rl_allow_tail_full_depth = (
        sampler.temperature <= 0
        and adaptive_policy is None
        and adaptive_width_policy is None
        and draft_margin_threshold is None
    )
    _lc_max_draft_env = _env_int("MTPLX_LOOKUP_CHAIN_MAX_DRAFT_LEN", 0)
    _lc_skip_verify_snapshot = _skip_verify_snapshot()
    _omit_bonus_enabled = _omit_speculative_bonus_enabled()
    _batched_greedy_accept_enabled = _env_enabled_default_on("MTPLX_BATCHED_GREEDY_ACCEPT")
    _v3_verifier_env_enabled = _env_truthy("MTPLX_V3_VERIFIER")
    _v3_native_grammar_cb = _env_truthy("MTPLX_V3_NATIVE_GRAMMAR_CB")
    _v3_grammar_route_counts: Counter[str] = Counter()
    while len(tokens) < max_tokens:
        if _lookup_slot is not None and _lookup_synced_len < len(tokens):
            _lookup_slot.append_committed(tokens[_lookup_synced_len:])
            _lookup_synced_len = len(tokens)
        if _vocab_guard is not None:
            _vocab_guard.observe(tokens)
            if _vocab_guard.full != _vocab_guard_applied_full:
                # The draft forward reads the guard's head itself; the sampled
                # chain reads a row, so it moves to the plan of the same head.
                _vocab_guard_applied_full = _vocab_guard.full
                if _sampled_chain_compact_plan is not None:
                    if _vocab_guard.full:
                        if _sampled_chain_full_plan is None and _sampled_chain_full_reason is None:
                            with _unwrap_c2f_full_head_scope(rt):
                                _sampled_chain_full_plan, _sampled_chain_full_reason = (
                                    _qwen4_sampled_chain.claim_full(rt, draft_sampler)
                                )
                        _sampled_chain_plan = _sampled_chain_full_plan
                    else:
                        _sampled_chain_plan = _sampled_chain_compact_plan
        if first_round_snapshot is None and step >= 1:
            # Top of iteration 2: the cumulative timers now hold exactly
            # round 1's totals. Pure bookkeeping — no evaluation forced.
            first_round_snapshot = {
                "wall_s": time.perf_counter() - decode_loop_entered_s,
                "draft_time_s": float(draft_time),
                "verify_time_s": float(verify_time),
                "verify_forward_time_s": float(verify_forward_time),
                "accept_time_s": float(accept_time),
                "verify_calls": int(verify_calls),
                "committed_tokens": len(tokens),
            }
        _policy_draft_before, _policy_verify_before = draft_time, verify_time
        _policy_traces_before = (
            compiled_verify_bank.stats["traces"]
            if compiled_verify_bank is not None else 0
        )
        repetition_result = _trim_repeated_suffix(
            tokens, repetition_config, repetition_long_cycle
        )
        if repetition_result is not None:
            if _lookup_slot is not None:
                _lookup_slot.rollback(len(tokens))
                _lookup_synced_len = len(tokens)
            events.append(
                {
                    "step": step,
                    "repetition_stop": {
                        "reason": repetition_result.reason,
                        "block_tokens": repetition_result.block_tokens,
                        "repeats": repetition_result.repeats,
                        "trimmed_tokens": repetition_result.repeated_tokens,
                    },
                }
            )
            streamed_token_count = min(streamed_token_count, len(tokens))
            emit_trace(force=True)
            break
        if _loop_guard is not None:
            _guard_transition = _loop_guard.observe(tokens)
            if _guard_transition is not None:
                append_event(
                    {
                        "step": step,
                        "loop_guard": {
                            "transition": _guard_transition,
                            "completion_tokens": len(tokens),
                            **_loop_guard.summary(),
                        },
                    }
                )
        if _thinking_guard is not None:
            _tg_transition = _thinking_guard.observe(tokens)
            if _tg_transition is not None:
                append_event(
                    {
                        "step": step,
                        "thinking_guard": {
                            "transition": _tg_transition,
                            "completion_tokens": len(tokens),
                            **_thinking_guard.summary(),
                        },
                    }
                )
        _guard_armed = _loop_guard is not None and _loop_guard.armed
        _steer_active = _guard_armed or (
            _thinking_guard is not None and _thinking_guard.steering_active
        )
        if constraint is not None:
            # Sync the matcher through the previous cycle's committed window
            # BEFORE masking this cycle's primary — a stale matcher would
            # compute the mask at the wrong grammar position.
            constraint.advance_many(tokens[constraint_synced_tokens:])
            constraint_synced_tokens = len(tokens)
            if (
                constraint.stopped
                and tokens
                and not _is_stop(tokens[-1], stop_token_ids)
            ):
                append_event({"step": len(tokens), "constraint_stop": True})
                break
        if compiled_verify_bank is not None:
            # Grow the fast path's bank for this round before anything of it
            # runs. When the memory is not there even after the session bank
            # gave way, the answer ends here with every committed token whole
            # (finish_reason "length"), instead of failing mid-stream.
            try:
                compiled_verify_bank.reserve_fixed_m4_round(
                    cache,
                    committed_count=len(tokens) - (1 if pending_primary is not None else 0),
                    copy_window=(1 + max(4, int(ccopy_k))) if ccopy_active else 0,
                )
            except FixedM4GrowthRefused as exc:
                memory_stop = {**exc.receipt, "completion_tokens": len(tokens)}
                append_event({"step": step, "memory_stop": memory_stop})
                break
        primary_already_emitted = pending_primary is not None
        if pending_primary is None:
            primary_row = logits[0]
            if constraint is not None:
                # Every cycle's fresh position samples from the constrained
                # target distribution; the verify window below masks each of
                # its rows the same way (mask_window_logits).
                primary_row = constraint.mask_logits_row(primary_row)
            primary, _ = _sample_from_logits(
                primary_row,
                sampler,
                rng,
                token_counts=Counter(tokens) if _penalties_active else None,
                penalty_overlay=(
                    _steer_overlay(tokens) if _steer_active else None
                ),
            )
            if first_primary_sample_time_s == 0.0:
                # First primary token sampled: any lazy tail forced by
                # touching the seed logits has just been paid. Passive read.
                first_primary_sample_time_s = (
                    time.perf_counter() - decode_loop_entered_s
                )
            if first_token_logprobs_top_k is not None and not tokens:
                # logits[0], not primary_row: the raw target distribution,
                # before the grammar mask and sampler shaping.
                first_logprobs = first_token_logprobs(
                    logits[0], token_id=primary, top_k=first_token_logprobs_top_k
                )
            tokens.append(primary)
            emit_new_tokens()
            if constraint is not None:
                # Everything later this cycle (copy-block truncation, the
                # accept-loop clamp, bonus checks) validates windows that
                # FOLLOW the primary, so consume it now.
                constraint.advance_many(tokens[constraint_synced_tokens:])
                constraint_synced_tokens = len(tokens)
        else:
            primary = pending_primary
            pending_primary = None
        planned_depth = (
            adaptive_policy.current_depth
            if adaptive_policy is not None
            else speculative_depth
        )
        if adaptive_policy is None and late_depth_switch_after > 0:
            planned_depth = (
                late_depth_after
                if len(tokens) >= late_depth_switch_after
                else late_depth_before
            )
        planned_depth = max(1, min(int(planned_depth), int(speculative_depth)))
        event = {
            "step": step,
            "primary": primary,
            "primary_already_emitted": primary_already_emitted,
            "depth": planned_depth,
            "requested_depth": requested_speculative_depth,
            "drafts": [],
            "accepted_depths": 0,
            "rejected_at_depth": None,
            "gated_stop_depth": None,
            "mtp_history_policy": mtp_history_policy,
            "verify_strategy": verify_strategy,
            "verify_core": verify_core_backend.replace("_", "-"),
            "draft_core": draft_core,
        }
        if late_depth_switch_after > 0:
            event["late_depth_switch"] = {
                "after_tokens": int(late_depth_switch_after),
                "before": int(late_depth_before),
                "after": int(late_depth_after),
            }
        if long_context_depth_policy.get("active"):
            event["long_context_mtp_depth_policy"] = long_context_depth_policy
        if mtp_position_mode not in {"", "0", "off", "false", "default", "cache"}:
            event["mtp_position"] = {
                "mode": mtp_position_mode,
                "cap": int(mtp_position_cap),
                "period": int(mtp_position_period),
                "base": int(mtp_position_base),
                "history_offset": _mtp_cache_offset(mtp_history_cache),
            }
        if online_hidden_enabled:
            event["online_hidden_corrector"] = {
                "alpha": float(online_hidden_corrector_alpha),
                "decay": float(online_hidden_corrector_decay),
                "warmup": int(online_hidden_corrector_warmup),
                "max_feed_depth": int(online_hidden_max_feed_depth),
                "key": online_hidden_corrector_key,
            }
        correction_cache_enabled = online_correction_cache or prompt_correction_cache
        if correction_cache_enabled:
            event["online_correction_cache"] = {
                "enabled": bool(online_correction_cache),
                "prompt_enabled": bool(prompt_correction_cache),
                "min_depth": int(online_correction_cache_min_depth),
                "prompt_min_depth": int(prompt_correction_cache_min_depth),
                "key_policy": online_correction_cache_key,
            }
        if adapter_ensemble_q:
            event["adapter_ensemble_q"] = {
                "enabled": True,
                "epsilon": float(adapter_ensemble_epsilon),
                "min_depth": int(adapter_ensemble_min_depth),
            }
        if mtp_topk_reranker is not None:
            event["mtp_topk_reranker"] = mtp_topk_reranker.to_dict()
        step += 1
        if len(tokens) >= max_tokens or _is_stop(primary, stop_token_ids):
            if stop_origin is None and _is_stop(primary, stop_token_ids):
                stop_origin = "primary"
            # The primary that ends the response here -- freshly sampled from
            # the last row, or a deferred correction / bonus folded into this
            # cycle -- has been COMMITTED but never FORWARDED: the verify that
            # would have consumed it never runs. Re-arm it as the pending
            # primary so the final-pending commit below extends the trunk
            # cache (and the committed MTP history) by exactly this token.
            # Without it the banked generation-final state is one token short
            # of the prompt+tokens key the server files it under, and the
            # next warm turn decodes as if this turn's terminator never
            # existed; positions stay contiguous so nothing downstream can
            # tell (three audits, 2026-09-07/08; the greedy deferred
            # correction was the common trigger, temperature-0 agent clients
            # such as Cline hit it every turn).
            pending_primary = int(primary)
            emit_round(event)
            emit_trace()
            break

        cycle_depth = min(planned_depth, max_tokens - len(tokens))
        cycle_draft_reader = adaptive_width_cycle_readers[
            min(cycle_depth - 1, len(adaptive_width_cycle_readers) - 1)
        ]
        adaptive_width_decision_margins: list[float] = []
        draft_tokens: list[int | None] = []
        draft_probs: list[np.ndarray | None] = []
        # Parallel to draft_tokens when _draft_conf_trace: p(drafted) per
        # depth, None where a lane has no draft logits (device cores, cc).
        draft_confidences: list[float | None] = []
        draft_cache_keys: list[tuple[int, ...]] = []
        draft_hidden_for_update: list[mx.array] = []
        draft_hidden_update_keys: list[object] = []
        if _mtp_history_uses_committed_cache(mtp_history_policy):
            if (
                mtp_history_live_reset_threshold > 0
                and mtp_history_cache is not None
                and mtp_history_live_appended >= mtp_history_live_reset_threshold
            ):
                # This generation grew the draft-history cache past the live
                # bound: reset and regrow. The base keeps append positions
                # continuous.
                mtp_history_position_base += (
                    (_mtp_cache_offset(mtp_history_cache) or 0)
                    + (0 if _pending_mtp_advance is None else _pending_mtp_advance.rows)
                )
                _pending_mtp_advance = None
                mtp_history_cache = rt.make_mtp_cache()
                mtp_history_live_resets += 1
                mtp_history_live_appended = 0
                # Dense-path image request: the fresh cache restarts at row
                # 0 and will only ever hold rows past the prompt, where the
                # stock rope is exactly the image-request rope. Not counted.
                _dense_mrope_release_draft_head(_dense_mrope_request, None)
            mtp_cache = mtp_history_cache
            _pending_rows = 0 if _pending_mtp_advance is None else _pending_mtp_advance.rows
            cycle_mtp_offset = (_mtp_cache_offset(mtp_cache) or 0) + _pending_rows
        else:
            mtp_cache = (
                rt.make_mtp_cache() if mtp_cache_policy == "persistent" else None
            )
            _pending_rows = 0
            cycle_mtp_offset = None
        trace_current_mtp_cache = (
            mtp_cache if mtp_cache is not None else mtp_history_cache
        )
        if qsa_mtp_precompute_active and mtp_cache is not None:
            started_indexer_stage = time.perf_counter()
            mtp_indexer_plans = precompute_and_stage_qsa_replay_caches(
                mtp_cache,
                window_tokens=cycle_depth + _pending_rows,
            )
            if mtp_indexer_plans:
                elapsed_indexer_stage = time.perf_counter() - started_indexer_stage
                draft_time += elapsed_indexer_stage
                _add_timing(
                    event,
                    "mtp_indexer_precompute",
                    elapsed_indexer_stage,
                )
        # ---- context-copy as DRAFT SOURCE (target_prefix takeover lane) ----
        # The block-round machinery is NOT AR-exact on this lane: its T+1-row
        # block forward runs M>2 kernel paths (stock gather_qmm fallbacks)
        # whose retained rows differ at ulp scale from the M<=2 decode path,
        # surfacing as delayed argmax flips (windows 083910/085411).  Feeding
        # the copy match as the depth-1 draft keeps every forward on the
        # proven 2-row cycle: the accepted token is always the pre-sampled
        # target id, so the emitted stream is bit-exact for ANY draft source,
        # at any temperature.  MTP head compute is skipped during a streak.
        if ccopy_active and _ccopy_takes_over_lane:
            if _cc_src_idx is not None:
                for _cc_committed in tokens[_cc_src_check_from:]:
                    if _cc_src_idx < len(prompt_ids) and int(_cc_committed) == int(
                        prompt_ids[_cc_src_idx]
                    ):
                        _cc_src_idx += 1
                        # Acceptance stats count only tokens WE drafted; a
                        # bonus/primary token that happens to continue the
                        # prompt match advances the streak but is the
                        # verify's own win, not copy acceptance.
                        if _cc_streak_outstanding > 0:
                            _cc_streak_outstanding -= 1
                            _cc_streak_accepted += 1
                            ccopy_accepted += 1
                    else:
                        _cc_src_idx = None
                        _cc_streak_outstanding = 0
                        break
                if _cc_src_idx is not None and _cc_src_idx >= len(prompt_ids):
                    _cc_src_idx = None
                if _cc_src_idx is None:
                    # Streak over: same acceptance-EMA suspend/backoff contract
                    # as the round path, per streak.
                    _cc_ratio = (
                        _cc_streak_accepted / _cc_streak_drafted
                        if _cc_streak_drafted
                        else 0.0
                    )
                    ccopy_ema = 0.7 * ccopy_ema + 0.3 * min(1.0, _cc_ratio)
                    ccopy_seen += 1
                    if _cc_ratio >= 0.5:
                        ccopy_backoff = 64
                    if ccopy_seen >= 3 and ccopy_ema < 0.35:
                        ccopy_suspend_until = len(tokens) + ccopy_backoff
                        ccopy_backoff = min(ccopy_backoff * 2, 4096)
                        ccopy_ema, ccopy_seen = 0.5, 0
                        ccopy_suspensions += 1
            _cc_src_check_from = len(tokens)
            if _cc_src_idx is None and len(tokens) >= ccopy_suspend_until:
                ccopy_probes += 1
                _cc_pos, _cc_ext = ccopy_index.find(
                    _JoinedTokens(prompt_ids, tokens), max_pos=len(prompt_ids)
                )
                if (
                    _cc_pos is not None
                    and _cc_ext >= ccopy_min_ext
                    and int(_cc_pos) < len(prompt_ids)
                ):
                    _cc_src_idx = int(_cc_pos)
                    _cc_streak_drafted = 0
                    _cc_streak_accepted = 0
                    _cc_streak_outstanding = 0
                    ccopy_rounds += 1
                    event["context_copy"] = {
                        "mode": "draft_source",
                        "extension": int(_cc_ext),
                        "at_tokens": len(tokens),
                        "block": 0,
                        "accepted": 0,
                        "correction": None,
                    }
        # Sync primary into 4-gram lookup slot so the 4-gram tail ends at `primary`.
        if _lookup_slot is not None and _lookup_synced_len < len(tokens):
            _lookup_slot.append_committed(tokens[_lookup_synced_len:])
            _lookup_synced_len = len(tokens)
        # ---- context-copy round: verbatim block from context, no MTP compute this cycle ----
        if (
            ccopy_active
            and not _v3_lookup_priority
            and _ccopy_capture_lane
            and cycle_depth >= 1
            and len(tokens) >= ccopy_suspend_until
        ):
            if _cc_gate is not None:
                _cc_gate.cycle(len(tokens), verify_calls)
            _cc_hist = _JoinedTokens(prompt_ids, tokens)
            ccopy_probes += 1
            # Prompt-only contract: candidates whose continuation starts at the
            # prompt edge are dropped inside find() (the best VALID match wins),
            # and the block is sliced from the prompt and capped at its
            # boundary — never from already-generated output (self-repetition).
            _cc_pos, _cc_ext = ccopy_index.find(_cc_hist, max_pos=len(prompt_ids))
            _cc_block: list[int] = []
            if _cc_pos is not None and _cc_ext >= ccopy_min_ext:
                # Probation: full-size blocks only after the acceptance EMA
                # proves this content pays (>=2 sampled rounds holding the
                # 0.5 starting EMA or better). Misfired 16-24-token blocks
                # are ~4x-cost verify forwards, and short coding-agent turns
                # re-paid that tuition every turn before suspension armed
                # (2026-08-29: verify 60-88 ms/round at 8k ctx, 21/96 copy
                # tokens accepted, whole-turn decode 27 tok/s).
                _cc_k_now = (
                    ccopy_k
                    if (ccopy_seen >= 2 and ccopy_ema >= 0.5)
                    else ccopy_probation_k
                )
                _cc_klen = block_for_ext(_cc_ext, _cc_k_now)
                if sampler.temperature <= 0 and row_stable_verify_enabled():
                    # Issue #700: keep greedy verify width 1 + len(_cc_block) <= 8
                    # so SDPA stays in MLX's bit-exact sdpa_vector kernel instead
                    # of crossing into steel_attention at L_q >= 9.
                    _cc_klen = min(_cc_klen, 7)
                if _cc_gate is not None:
                    _cc_klen = _cc_gate.plan(_cc_klen)  # _cc_gate: 0 means no copy round this cycle
                _cc_block = [int(t) for t in prompt_ids[_cc_pos:_cc_pos + _cc_klen]]
                _cc_block = _cc_block[: max(1, max_tokens - len(tokens))]
                if constraint is not None:
                    # Truncate the copy proposal at the first grammar-illegal
                    # token so masked rejections stay rare instead of
                    # systematic; an empty result falls through to the normal
                    # MTP round (#186 phase 3).
                    _cc_block = _cc_block[: constraint.validate_prefix(_cc_block)]
            _cc_bank_route = (
                _cc_block
                and compiled_verify_bank is not None
                and copy_bank_enabled
            )
            # Bank-routed copy blocks v2 (2026-08-26, HYPER-PLAN 0.2): dispatch
            # the block at its NATIVE ladder length through the compiled bank's
            # extended window — routing only, the proposal is byte-unchanged.
            # v1 capped the block to the bank's MTP window (<=5 tokens), which
            # changed the trajectory (different acceptance stream) and made
            # short blocks re-probe more; it was falsified as a net win
            # (MEASUREMENTS 2026-08-25 12:05, 13.97 vs 16.08 tps). The eager
            # block forward costs ~380 ms FLAT in T at 88k (eager-graph
            # pathology; MEASUREMENTS 2026-08-25 11:26) vs ~137 ms through the
            # compiled path; the bank refuses ineligible calls internally and
            # its fallback is the identical runtime forward with the same
            # capture backend, so the route is pure dispatch cost either way.
            if _cc_bank_route and not _cc_bank_prewarmed:
                _cc_bank_prewarmed = True
                if _env_truthy("MTPLX_CCOPY_BANK_PREWARM"):
                    # Opt-in: pay each ladder length's one-time mx.compile
                    # trace here (once per process — shared traces) so A/B
                    # cells measure steady-state block rounds, not first-trace
                    # spikes. Ext domain mirrors NgramIndex.find.
                    _cc_ladder = sorted(
                        {
                            1
                            + (
                                min(7, block_for_ext(_cc_e, ccopy_k))
                                if sampler.temperature <= 0 and row_stable_verify_enabled()
                                else block_for_ext(_cc_e, ccopy_k)
                            )
                            for _cc_e in range(
                                0, max(0, ccopy_ng_max - ccopy_ng_min) + 1
                            )
                        }
                    )
                    with row_stable_verify(sampler.temperature <= 0):
                        compiled_verify_bank.prewarm_extended_lengths(
                            cache, _cc_ladder, hidden_variant=base_hidden_variant
                        )
            if _cc_block:
                _cc_T = 1 + len(_cc_block)
                if qsa_mtp_precompute_active:
                    started_indexer_stage = time.perf_counter()
                    target_indexer_plans = precompute_and_stage_qsa_replay_caches(
                        cache,
                        window_tokens=_cc_T,
                    )
                    if target_indexer_plans:
                        _add_timing(
                            event,
                            "target_indexer_precompute",
                            time.perf_counter() - started_indexer_stage,
                        )
                _cc_before = None
                if not _lc_skip_verify_snapshot:
                    started = time.perf_counter()
                    _cc_before = snapshot_untrimmable_cache(cache)
                    snapshot_time += time.perf_counter() - started
                _cc_prof = _env_truthy("MTPLX_CCOPY_PROF")
                _cc_stats_before = None
                if _cc_prof and _cc_bank_route:
                    _cc_stats_before = (
                        int(compiled_verify_bank.stats["traces"]),
                        int(compiled_verify_bank.stats["fallback_calls"]),
                    )
                started_forward = time.perf_counter()
                with (
                    _decode_trunk_scope(vision_splice),
                    row_stable_verify(sampler.temperature <= 0),
                ):
                    event["verify_width"] = 1 + len(_cc_block)
                    if _cc_bank_route:
                        # Native-length dispatch; the bank's extended window
                        # accepts T up to MTPLX_CCOPY_BANK_MAX_LEN and falls
                        # back internally (same runtime forward, same capture
                        # backend — byte-identical to the eager branch) when
                        # a gate refuses.
                        _cc_logits, _cc_hidden, _cc_captures = (
                            compiled_verify_bank.forward_ar_capture(
                                mx.array([[primary] + _cc_block]),
                                cache=cache,
                                return_hidden=True,
                                hidden_variant=base_hidden_variant,
                                extended_window=True,
                                committed_count=len(tokens) - 1,
                            )
                        )
                        event["verify_route"] = (
                            compiled_verify_bank.last_dispatch_route("ccopy_bank")
                        )
                        compiled_verify_bank.stats["copy_rounds_offered"] = (
                            compiled_verify_bank.stats.get("copy_rounds_offered", 0) + 1
                        )
                    else:
                        event["verify_route"] = "ccopy_block"
                        if compiled_verify_bank is not None:
                            compiled_verify_bank.reserve_fixed_m4_window(
                                cache,
                                committed_count=len(tokens) - 1,
                                window_tokens=_cc_T,
                            )
                        # Generic (non fixed-M4) banks reserve nothing for a
                        # copy window; grow their fixed buffers before the
                        # forward builds its mask. Without this a block that
                        # straddled the growth edge lost its rows past the
                        # end (functional clamp) or failed the write.
                        _cc_grown = ensure_eager_window_capacity(cache, _cc_T)
                        if _cc_grown:
                            ccopy_capacity_growths += 1
                            event["ccopy_capacity_growth"] = int(_cc_grown)
                        _cc_logits, _cc_hidden, _cc_captures = rt.forward_ar_capture(
                            mx.array([[primary] + _cc_block]),
                            cache=cache,
                            return_hidden=True,
                            hidden_variant=base_hidden_variant,
                            capture_backend=verify_core_backend,
                        )
                # Masked copy for acceptance only; the raw rows stay in
                # _cc_logits for the row kept below (see accept_logits in the
                # MTP verify window).
                _cc_accept = (
                    constraint.mask_window_logits(_cc_logits, _cc_block)
                    if constraint is not None
                    else _cc_logits
                )
                _cc_t_build = time.perf_counter()
                if sampler.temperature <= 0:
                    _cc_g = [int(x) for x in mx.argmax(_cc_accept[0], axis=-1).tolist()]
                else:
                    mx.eval(_cc_accept)
                _cc_t_eval = time.perf_counter()
                elapsed_verify = time.perf_counter() - started_forward
                verify_forward_time += elapsed_verify
                verify_time += elapsed_verify
                target_time += elapsed_verify
                verify_calls += 1
                _cc_correction: int | None = None
                if sampler.temperature <= 0:
                    _cc_nacc = 0
                    for _cc_d, _cc_t in zip(_cc_block, _cc_g):
                        if _cc_d == _cc_t:
                            _cc_nacc += 1
                        else:
                            break
                else:
                    # The copy block is a point-mass proposal, so each copied
                    # token is accepted with the target's own shaped
                    # probability of that token, and a rejection samples the
                    # residual (target with the copied token's mass removed,
                    # renormalized). Identical probability-ratio contract to
                    # the MTP verify path: the emitted stream follows the
                    # target sampling distribution exactly at any temperature.
                    _cc_nacc, _cc_correction = _point_mass_block_accept(
                        _cc_accept[0], _cc_block, sampler, rng
                    )
                # An accepted stop token ends the response: never accept, commit,
                # or select state past it (mirrors the MTP acceptance loop's stop
                # break). Every downstream boundary — capture-commit trim, the
                # logits/hidden row, MTP history, and the emitted tokens — derives
                # from _cc_nacc, so capping it here keeps them all at the stop. A
                # rejection past the stop is void: the response is already over.
                for _cc_i in range(_cc_nacc):
                    if _is_stop(int(_cc_block[_cc_i]), stop_token_ids):
                        _cc_nacc = _cc_i + 1
                        _cc_correction = None
                        break
                _cc_t_accept = time.perf_counter()
                _cc_m = _cc_nacc + 1
                _cc_ok = True
                if _cc_nacc < len(_cc_block):
                    from .gdn_capture import commit_captured_prefix
                    started_commit = time.perf_counter()
                    _cc_ok = commit_captured_prefix(
                        cache, _cc_captures, keep_tokens=_cc_m, verified_tokens=_cc_T,
                    )
                    capture_commit_time += time.perf_counter() - started_commit
                if _cc_prof:
                    # Route attribution (v2): which dispatch served the round,
                    # whether this call paid a fresh mx.compile trace (the
                    # first-call-per-length cost that looked like a recurring
                    # "~240ms/call dispatch tax" in the v1 cell), and the
                    # bank's refusal reason when it fell back eager.
                    if _cc_stats_before is not None:
                        _cc_dtraces = (
                            int(compiled_verify_bank.stats["traces"])
                            - _cc_stats_before[0]
                        )
                        _cc_fell_back = (
                            int(compiled_verify_bank.stats["fallback_calls"])
                            - _cc_stats_before[1]
                        ) > 0
                        _cc_fb_reason = "-"
                        if _cc_fell_back:
                            _cc_fb_reason = (
                                compiled_verify_bank.last_fallback_reason or "-"
                            )
                        _cc_route = (
                            f"bank_eager:{_cc_fb_reason}"
                            if _cc_fell_back
                            else f"bank dtrace={_cc_dtraces}"
                        )
                    else:
                        _cc_route = "eager"
                    print(
                        f"[ccopy-prof] T={_cc_T} nacc={_cc_nacc} "
                        f"build={1000*(_cc_t_build-started_forward):.1f} "
                        f"eval={1000*(_cc_t_eval-_cc_t_build):.1f} "
                        f"accept={1000*(_cc_t_accept-_cc_t_eval):.1f} "
                        f"commit={1000*(time.perf_counter()-_cc_t_accept):.1f} "
                        f"route={_cc_route}",
                        file=sys.stderr, flush=True,
                    )
                if not _cc_ok:
                    # This capture core cannot commit a per-position prefix (for
                    # example final-state-only cores). Roll the whole block back,
                    # restore the primary's logits, and stop proposing copies.
                    if _cc_before is None:
                        raise RuntimeError(
                            "context-copy: capture commit failed and the verify "
                            "snapshot was skipped (MTPLX_SKIP_VERIFY_SNAPSHOT=1)"
                        )
                    started_rollback = time.perf_counter()
                    rollback_after_verify(cache, _cc_before, verified_tokens=_cc_T)
                    rollback_time += time.perf_counter() - started_rollback
                    started = time.perf_counter()
                    with (
                        _decode_trunk_scope(vision_splice),
                        row_stable_verify(sampler.temperature <= 0),
                    ):
                        _cc_l2, _cc_h2 = rt.forward_ar(
                            mx.array([[primary]]),
                            cache=cache,
                            return_hidden=True,
                            hidden_variant=base_hidden_variant,
                        )
                    _eval(_cc_l2, _cc_h2)
                    repair_time += time.perf_counter() - started
                    logits = _cc_l2[:, -1, :]
                    hidden = _cc_h2[:, -1:, :]
                    ccopy_active = False
                    ccopy_disabled_reason = "no_per_position_commit"
                    event["context_copy"] = {"disabled": "no_per_position_commit"}
                    emit_round(event)
                    continue
                _cc_round_pos = len(tokens)
                _cc_acc = _cc_block[:_cc_nacc]
                _cc_stop_idx = next((i for i, t in enumerate(_cc_acc)
                                     if _is_stop(int(t), stop_token_ids)), None)
                if _cc_stop_idx is not None:
                    _cc_acc = _cc_acc[:_cc_stop_idx + 1]
                tokens.extend(_cc_acc)
                _cc_finished = _cc_stop_idx is not None
                if _cc_finished:
                    stop_origin = "context_copy"
                if constraint is not None and _cc_correction is not None and (
                    constraint.validate_prefix([*_cc_acc, int(_cc_correction)])
                    != len(_cc_acc) + 1
                ):
                    # Backstop (the copy rows are masked, so the residual is
                    # legal): drop an illegal one; the next cycle's masked
                    # primary resamples the position.
                    _cc_correction = None
                if _cc_correction is not None and not _cc_finished:
                    # Exactness requires the rejected position's token to be
                    # the residual sample drawn above, not a fresh draw from
                    # the full distribution next cycle. Emit it now and defer
                    # its forward exactly like an MTP rejection: the pending
                    # primary's KV is computed by whichever forward runs next.
                    tokens.append(int(_cc_correction))
                    correction_tokens += 1
                    pending_primary = int(_cc_correction)
                    if _is_stop(int(_cc_correction), stop_token_ids):
                        _cc_finished = True
                        stop_origin = "residual_correction"
                ccopy_rounds += 1
                ccopy_drafted += len(_cc_block)
                ccopy_accepted += _cc_nacc
                if _cc_gate is not None:
                    _cc_gate.observe_copy(len(_cc_block), _cc_nacc)
                if _cc_nacc:
                    ccopy_blocks_accepted += 1
                ccopy_ema = 0.7 * ccopy_ema + 0.3 * (_cc_nacc / len(_cc_block))
                ccopy_seen += 1
                if _cc_nacc / len(_cc_block) >= 0.5:
                    ccopy_backoff = 64          # copy is paying again: full retry rate
                if ccopy_seen >= 3 and ccopy_ema < 0.35:
                    # acceptance collapsed (novel region with incidental repeats):
                    # suspend copy rounds and let the MTP head work; retry with
                    # exponential backoff so recurring probes stay cheap
                    ccopy_suspend_until = len(tokens) + ccopy_backoff
                    ccopy_backoff = min(ccopy_backoff * 2, 4096)
                    ccopy_ema, ccopy_seen = 0.5, 0
                    ccopy_suspensions += 1
                event["accepted_depths"] = int(_cc_nacc)
                event["context_copy"] = {
                    "block": len(_cc_block),
                    "accepted": _cc_nacc,
                    "extension": int(_cc_ext),
                    "time_s": float(elapsed_verify),
                    "correction": (
                        int(_cc_correction) if _cc_correction is not None else None
                    ),
                    # Completion-stream position of the round (tokens emitted
                    # BEFORE this round's block landed): byte-exactness gates
                    # correlate a divergence index with round windows to tell
                    # an accept/continuation fault from post-commit state
                    # corruption.
                    "at_tokens": int(_cc_round_pos),
                }
                # Committed-history MTP caches pair every committed token with the
                # hidden state of the token before it, including (previous hidden,
                # primary), which the drafting path would normally have added.
                if _mtp_history_uses_committed_cache(mtp_history_policy) and mtp_cache is not None:
                    _cc_committed_toks = [primary] + _cc_acc
                    _cc_hiddens = mx.concatenate(
                        [hidden, _cc_hidden[:, : len(_cc_acc), :]], axis=1
                    )
                    draft_time += append_mtp_history(
                        mtp_cache, _cc_hiddens, _cc_committed_toks
                    )
                logits = _cc_logits[:, _cc_m - 1, :]
                hidden = _cc_hidden[:, _cc_m - 1:_cc_m, :]
                _record_bank_round_coverage(
                    route=str(event.get("verify_route", "ccopy_block")),
                    used_bank=bool(_cc_bank_route),
                    proposal_source="context_copy",
                )
                emit_round(event)
                emit_new_tokens()
                if _cc_finished:
                    break
                continue
        # ---- context-copy block rounds, BATCHED lane (2026-08-28) ----------
        # The qwen4_exp family runs verify_strategy="batched", which the copy
        # gate above never covered: grounded re-emission (file rewrites, code
        # edits) decoded at plain MTP depth. A block round here forwards
        # [primary]+block through the lane's normal verify forward (family
        # capture scope armed) and commits the accepted prefix through the
        # family capture-commit — row-count generic — with the capture-lane's
        # rollback + primary re-forward as the refusal fallback. Acceptance is
        # the identical point-mass probability-ratio contract, so the emitted
        # stream follows the target sampling law exactly at any temperature.
        if (
            ccopy_active
            and not _v3_lookup_priority
            and _ccopy_batched_lane
            and cycle_depth >= 1
            and len(tokens) >= ccopy_suspend_until
        ):
            if _cc_gate is not None:
                _cc_gate.cycle(len(tokens), verify_calls)
            _cb_hist = _JoinedTokens(prompt_ids, tokens)
            ccopy_probes += 1
            _cb_pos, _cb_ext = ccopy_index.find(_cb_hist, max_pos=len(prompt_ids))
            _cb_block: list[int] = []
            if _cb_pos is not None and _cb_ext >= ccopy_min_ext:
                # Same probation contract as the capture lane: full-size
                # blocks only after the acceptance EMA proves this content
                # pays (>=2 sampled rounds holding the 0.5 starting EMA).
                _cb_k_now = (
                    ccopy_k
                    if (ccopy_seen >= 2 and ccopy_ema >= 0.5)
                    else ccopy_probation_k
                )
                _cb_klen = block_for_ext(_cb_ext, _cb_k_now)
                if sampler.temperature <= 0 and row_stable_verify_enabled():
                    # Issue #700: keep greedy verify width 1 + len(_cb_block) <= 8
                    # so SDPA stays in MLX's bit-exact sdpa_vector kernel instead
                    # of crossing into steel_attention at L_q >= 9.
                    _cb_klen = min(_cb_klen, 7)
                if _cc_gate is not None:
                    _cb_klen = _cc_gate.plan(_cb_klen)  # _cc_gate: 0 means no copy round this cycle
                _cb_block = [int(t) for t in prompt_ids[_cb_pos:_cb_pos + _cb_klen]]
                _cb_block = _cb_block[: max(1, max_tokens - len(tokens))]
                if constraint is not None:
                    _cb_block = _cb_block[: constraint.validate_prefix(_cb_block)]
            if _cb_block:
                _cb_T = 1 + len(_cb_block)
                if compiled_verify_bank is not None:
                    try:
                        compiled_verify_bank.reserve_fixed_m4_window(
                            cache,
                            committed_count=len(tokens) - 1,
                            window_tokens=_cb_T,
                        )
                    except FixedM4GrowthRefused as exc:
                        # The primary was emitted, but no row of this copy
                        # window has run. The round's existing grant holds
                        # this one token: let final capture commit it before
                        # handing the conversation back to the session bank.
                        pending_primary = int(primary)
                        memory_stop = {**exc.receipt, "completion_tokens": len(tokens)}
                        event["memory_stop"] = memory_stop
                        emit_round(event)
                        break
                if qsa_mtp_precompute_active:
                    started_indexer_stage = time.perf_counter()
                    target_indexer_plans = precompute_and_stage_qsa_replay_caches(
                        cache,
                        window_tokens=_cb_T,
                    )
                    if target_indexer_plans:
                        _add_timing(
                            event,
                            "target_indexer_precompute",
                            time.perf_counter() - started_indexer_stage,
                        )
                # The commit path (family replay or rollback) needs the
                # pre-verify snapshot regardless of MTPLX_SKIP_VERIFY_SNAPSHOT:
                # a block round without one cannot repair a partial accept.
                started = time.perf_counter()
                _cb_before = (
                    snapshot_untrimmable_cache_lazy(cache)
                    if family_capture_commit_active
                    else snapshot_untrimmable_cache(cache)
                )
                snapshot_time += time.perf_counter() - started
                _cb_scope = (
                    rt.model.verify_capture_scope()
                    if family_capture_commit_active
                    else contextlib.nullcontext()
                )
                # The QSA window was reserved before staging the copy. Grow
                # any remaining dense buffers before the forward too: a
                # restored entry may carry only its step rounding as slack.
                _cb_grown = ensure_eager_window_capacity(cache, _cb_T)
                if _cb_grown:
                    ccopy_capacity_growths += 1
                    event["ccopy_capacity_growth"] = int(_cb_grown)
                started_forward = time.perf_counter()
                _cb_ids = mx.array([[int(primary), *_cb_block]])
                with (
                    _decode_trunk_scope(vision_splice),
                    model_forward_kind("target_verify"),
                    row_stable_verify(sampler.temperature <= 0),
                    _cb_scope,
                ):
                    # A full-length block replays on the fixed-M4 bank when
                    # compiled copy windows are on; None is the eager forward.
                    _cb_compiled = (
                        compiled_verify_bank.replay_fixed_m4_copy_window(
                            _cb_ids,
                            widths=_cb_compiled_widths,
                            host_input_ids=[int(primary), *_cb_block],
                            completion_tokens=tokens,
                            committed_count=len(tokens) - 1,
                            cache=cache,
                        )
                        if _cb_compiled_widths
                        else None
                    )
                    if _cb_compiled is not None:
                        _cb_logits, _cb_hidden = _cb_compiled
                    else:
                        _cb_logits, _cb_hidden = rt.forward_ar(
                            _cb_ids,
                            cache=cache,
                            return_hidden=True,
                            hidden_variant=base_hidden_variant,
                        )
                        _note_demotion("copy_round_eager", _COPY_ROUND_EAGER_REASON)
                # Masked copy for acceptance only; the raw rows stay in
                # _cb_logits for the row kept below (see accept_logits in the
                # MTP verify window).
                _cb_accept = (
                    constraint.mask_window_logits(_cb_logits, _cb_block)
                    if constraint is not None
                    else _cb_logits
                )
                if sampler.temperature <= 0:
                    _cb_g = [int(x) for x in mx.argmax(_cb_accept[0], axis=-1).tolist()]
                else:
                    mx.eval(_cb_accept)
                elapsed_verify = time.perf_counter() - started_forward
                # Route Tape: the batched-lane copy block is a verify round like any other;
                # it carries the block width so the census reads the copy lane's rounds.
                # A compiled copy window reports the bank's compiled block route.
                event["verify_route"] = (
                    compiled_verify_bank.last_dispatch_route("ccopy_bank")
                    if _cb_compiled is not None
                    else "ccopy_block"
                )
                event["verify_width"] = int(_cb_T)
                _add_timing(event, "verify_forward", elapsed_verify)
                verify_forward_time += elapsed_verify
                verify_time += elapsed_verify
                target_time += elapsed_verify
                verify_calls += 1
                _cb_correction: int | None = None
                if sampler.temperature <= 0:
                    _cb_nacc = 0
                    for _cb_d, _cb_t in zip(_cb_block, _cb_g):
                        if _cb_d == _cb_t:
                            _cb_nacc += 1
                        else:
                            break
                else:
                    _cb_nacc, _cb_correction = _point_mass_block_accept(
                        _cb_accept[0], _cb_block, sampler, rng
                    )
                for _cb_i in range(_cb_nacc):
                    if _is_stop(int(_cb_block[_cb_i]), stop_token_ids):
                        _cb_nacc = _cb_i + 1
                        _cb_correction = None
                        break
                _cb_m = _cb_nacc + 1
                _cb_ok = True
                if family_capture_commit_active:
                    started_commit = time.perf_counter()
                    _cb_ok = rt.model.commit_verified_window(
                        cache,
                        _cb_before.states if _cb_before is not None else None,
                        keep_tokens=_cb_m,
                        verified_tokens=_cb_T,
                    )
                    elapsed_commit = time.perf_counter() - started_commit
                    if _cb_ok:
                        capture_commit_time += elapsed_commit
                        _add_timing(event, "family_capture_commit", elapsed_commit)
                elif _cb_nacc < len(_cb_block):
                    started_trim_commit = time.perf_counter()
                    _cb_ok = trim_verified_window_to_prefix(
                        cache,
                        _cb_before,
                        verified_tokens=_cb_T,
                        keep_tokens=_cb_m,
                    )
                    if _cb_ok:
                        commit_time += time.perf_counter() - started_trim_commit
                if not _cb_ok:
                    # Cannot commit a per-position prefix on this cache stack:
                    # roll the whole block back, restore the primary's row,
                    # and stop proposing copies (mirrors the capture lane).
                    started_rollback = time.perf_counter()
                    rollback_after_verify(cache, _cb_before, verified_tokens=_cb_T)
                    rollback_time += time.perf_counter() - started_rollback
                    started = time.perf_counter()
                    with (
                        _decode_trunk_scope(vision_splice),
                        row_stable_verify(sampler.temperature <= 0),
                    ):
                        _cb_l2, _cb_h2 = rt.forward_ar(
                            mx.array([[primary]]),
                            cache=cache,
                            return_hidden=True,
                            hidden_variant=base_hidden_variant,
                        )
                    _eval(_cb_l2, _cb_h2)
                    repair_time += time.perf_counter() - started
                    logits = _cb_l2[:, -1, :]
                    hidden = _cb_h2[:, -1:, :]
                    ccopy_active = False
                    ccopy_disabled_reason = "no_per_position_commit"
                    event["context_copy"] = {"disabled": "no_per_position_commit"}
                    emit_round(event)
                    continue
                _cb_round_pos = len(tokens)
                _cb_acc = _cb_block[:_cb_nacc]
                event["accepted_depths"] = int(_cb_nacc)
                _cb_stop_idx = next(
                    (
                        i
                        for i, t in enumerate(_cb_acc)
                        if _is_stop(int(t), stop_token_ids)
                    ),
                    None,
                )
                if _cb_stop_idx is not None:
                    _cb_acc = _cb_acc[: _cb_stop_idx + 1]
                tokens.extend(_cb_acc)
                _cb_finished = _cb_stop_idx is not None
                if _cb_finished:
                    stop_origin = "context_copy"
                if constraint is not None and _cb_correction is not None and (
                    constraint.validate_prefix([*_cb_acc, int(_cb_correction)])
                    != len(_cb_acc) + 1
                ):
                    _cb_correction = None
                if _cb_correction is not None and not _cb_finished:
                    tokens.append(int(_cb_correction))
                    correction_tokens += 1
                    pending_primary = int(_cb_correction)
                    if _is_stop(int(_cb_correction), stop_token_ids):
                        _cb_finished = True
                        stop_origin = "residual_correction"
                ccopy_rounds += 1
                ccopy_drafted += len(_cb_block)
                ccopy_accepted += _cb_nacc
                if _cc_gate is not None:
                    _cc_gate.observe_copy(len(_cb_block), _cb_nacc)
                if _cb_nacc:
                    ccopy_blocks_accepted += 1
                ccopy_ema = 0.7 * ccopy_ema + 0.3 * (_cb_nacc / len(_cb_block))
                ccopy_seen += 1
                if _cb_nacc / len(_cb_block) >= 0.5:
                    ccopy_backoff = 64
                if ccopy_seen >= 3 and ccopy_ema < 0.35:
                    ccopy_suspend_until = len(tokens) + ccopy_backoff
                    ccopy_backoff = min(ccopy_backoff * 2, 4096)
                    ccopy_ema, ccopy_seen = 0.5, 0
                    ccopy_suspensions += 1
                event["context_copy"] = {
                    "lane": "batched",
                    "block": len(_cb_block),
                    "accepted": _cb_nacc,
                    "extension": int(_cb_ext),
                    "time_s": float(elapsed_verify),
                    "correction": (
                        int(_cb_correction) if _cb_correction is not None else None
                    ),
                    "at_tokens": int(_cb_round_pos),
                }
                if _mtp_history_uses_committed_cache(mtp_history_policy) and mtp_cache is not None:
                    _cb_committed_toks = [primary] + _cb_acc
                    _cb_hiddens = mx.concatenate(
                        [hidden, _cb_hidden[:, : len(_cb_acc), :]], axis=1
                    )
                    draft_time += append_mtp_history(
                        mtp_cache, _cb_hiddens, _cb_committed_toks
                    )
                logits = _cb_logits[:, _cb_m - 1, :]
                hidden = _cb_hidden[:, _cb_m - 1 : _cb_m, :]
                _record_bank_round_coverage(
                    route=str(event.get("verify_route", "ccopy_block")),
                    used_bank=bool(_cb_compiled is not None),
                    proposal_source="context_copy",
                )
                emit_round(event)
                emit_new_tokens()
                if _cb_finished:
                    break
                continue
        # ---- MTPLX v3 4-Gram Prompt & Self-Copy Lookup Chain (ON BY DEFAULT, Law 2) ----
        # Proposes verified prompt/self-copy chains with ZERO GPU draft dispatches,
        # preserving Astra B5 pre-draw strategy selection on greedy & sampled turns.
        if (
            _v3_lookup_active
            and _lookup_slot is not None
            and cycle_depth >= 1
            and not _steer_active
            and len(tokens) >= _lc_suspend_until
            and len(tokens) < max_tokens
            and (
                _v3_lookup_priority
                or not ccopy_active
                or len(prompt_ids) >= 16
                or len(tokens) < ccopy_suspend_until
            )
        ):
            _lc_max_draft = (
                max(1, min(31, _lc_max_draft_env))
                if _lc_max_draft_env > 0
                else max(1, min(31, int(getattr(_lookup_slot, "max_draft_len", 8) or 8)))
            )
            _lc_cap = max(1, min(_lc_max_draft, max_tokens - len(tokens)))
            if sampler.temperature <= 0 and row_stable_verify_enabled():
                _lc_cap = min(_lc_cap, 7)
            if _lookup_esc_gate is not None:
                _lc_row_cap = 8 if (sampler.temperature <= 0 and row_stable_verify_enabled()) else 15
                _lc_cap = _lookup_esc_gate.plan_block_k(
                    remaining_tokens=max_tokens - len(tokens),
                    row_stable_max_rows=_lc_row_cap,
                )
            _lc_prop = _lookup_slot.propose(max_draft_len=_lc_cap)
            if _lookup_esc_gate is not None and (_lc_prop is None or not _lc_prop.tokens):
                _lookup_esc_gate.observe_probe_miss()
            _lc_plan = _v3_select_proposal_strategy(
                has_lookup_hit=_lc_prop is not None and bool(_lc_prop.tokens),
                has_mtp=True,
                max_width=min(32, _lc_cap + 1),
            )
            _lc_b5_pre_draw_selections += 1
            if (
                _lc_plan.source == _V3ProposalSource.LOOKUP_COPY
                and _lc_prop is not None
                and _lc_prop.tokens
            ):
                _lc_block = [int(t) for t in _lc_prop.tokens[:_lc_cap]]
                if constraint is not None:
                    _lc_block = _lc_block[: constraint.validate_prefix(_lc_block)]
                _lc_fixed_m4_widths = (
                    (frozenset({4, 9}) | frozenset(_cb_compiled_widths or ()))
                    if (
                        qwen4_fixed_m4_compiled_verify
                        and family_capture_commit_active
                        and compiled_verify_bank is not None
                        and fixed_m4_copy_windows_enabled()
                    )
                    else ()
                )
                if _lc_fixed_m4_widths and _lc_block:
                    # Snap lookup chain length onto the compiled fixed-M4 ladder
                    # (T=4 reuses the already-live verify program with zero extra
                    # trace; T=9 covers long 8-token coding/copy chains).
                    if len(_lc_block) >= 8 and 9 in _lc_fixed_m4_widths:
                        _lc_block = _lc_block[:8]
                    elif len(_lc_block) >= 3 and 4 in _lc_fixed_m4_widths:
                        _lc_block = _lc_block[:3]
                    elif (1 + len(_lc_block)) not in _lc_fixed_m4_widths:
                        _lc_block = []
                if _lc_block:
                    if (
                        _round_lane is not None
                        and not _round_lane.sampled
                        and constraint is None
                        and not _steer_active
                        and mtp_cache is not None
                        and _mtp_history_uses_committed_cache(mtp_history_policy)
                        and not (_vocab_guard is not None and _vocab_guard.full)
                        and 1 <= len(_lc_block) <= min(4, _round_program.MAX_ROUND_DEPTH)
                    ):
                        if _pending_mtp_advance is not None and mtp_cache is mtp_history_cache:
                            draft_time += flush_pending_mtp_advance(mtp_cache)
                        _rl_lc_rotary = _mtp_position_offset(
                            _mtp_cache_offset(mtp_cache) or 0,
                            mode=mtp_position_mode,
                            cap=mtp_position_cap,
                            period=mtp_position_period,
                            base=mtp_position_base,
                        )
                        _rl_lc = _round_lane.round(
                            cache,
                            mtp_cache,
                            hidden,
                            int(primary),
                            committed_count=len(tokens) - 1,
                            stop=lambda token: _is_stop(token, stop_token_ids),
                            exact=True,
                            rng=rng,
                            depth=len(_lc_block),
                            max_new_tokens_remaining=max_tokens - len(tokens),
                            rope_delta=_dense_rope_delta,
                            draft_rotary_offset=_rl_lc_rotary,
                            proposal_tokens=_lc_block,
                        )
                        if _rl_lc is not None:
                            _rl_lc_nacc = int(_rl_lc["accepted"])
                            _rl_lc_acc = [int(t) for t in _lc_block[:_rl_lc_nacc]]
                            _rl_lc_anchor = (
                                int(_rl_lc["anchor"])
                                if _rl_lc["anchor"] is not None
                                else None
                            )
                            verify_calls += 1
                            verify_time += _rl_lc["seconds"]
                            verify_forward_time += _rl_lc["seconds"]
                            target_time += _rl_lc["seconds"]
                            _add_timing(event, "round_program", _rl_lc["seconds"])
                            event["verify_width"] = int(1 + len(_lc_block))
                            event["verify_route"] = "round_program_lookup_copy"
                            event["round_program"] = {
                                "native": bool(_rl_lc["native"]),
                                "lookup_copy": True,
                            }
                            _round_coverage.record_round(
                                native=bool(_rl_lc["native"]),
                                route="round_program_lookup_copy",
                                decline_reason=_rl_lc.get("mlx_reason"),
                                proposal_source="lookup_copy",
                                rope_delta_active=_rl_lc.get("rope_delta") is not None,
                            )
                            tokens.extend(_rl_lc_acc)
                            _rl_lc_finished = False
                            if _rl_lc_anchor is not None and len(tokens) < max_tokens:
                                tokens.append(_rl_lc_anchor)
                                pending_primary = _rl_lc_anchor
                                if _rl_lc_nacc == len(_lc_block):
                                    bonus_tokens += 1
                                else:
                                    correction_tokens += 1
                                if _is_stop(_rl_lc_anchor, stop_token_ids):
                                    _rl_lc_finished = True
                                    stop_origin = (
                                        "bonus"
                                        if _rl_lc_nacc == len(_lc_block)
                                        else "residual_correction"
                                    )
                            _lookup_slot.record_verification(
                                _rl_lc_acc,
                                bonus_token=_rl_lc_anchor,
                                rejected_count=max(0, len(_lc_block) - _rl_lc_nacc),
                            )
                            _lookup_synced_len = len(tokens)
                            _lc_rounds += 1
                            _lc_drafted += len(_lc_block)
                            _lc_accepted += _rl_lc_nacc
                            _lc_zero_draft_dispatches += 1
                            if _lc_prop.source == "self":
                                _lc_self_hits += 1
                            else:
                                _lc_prompt_hits += 1
                            _lc_ema = 0.7 * _lc_ema + 0.3 * (_rl_lc_nacc / len(_lc_block))
                            _lc_seen += 1
                            if _rl_lc_nacc / len(_lc_block) >= 0.5:
                                _lc_backoff = 64
                            if _lc_seen >= 3 and _lc_ema < 0.35:
                                _lc_suspend_until = len(tokens) + _lc_backoff
                                _lc_backoff = min(_lc_backoff * 2, 4096)
                                _lc_ema, _lc_seen = 0.5, 0
                                _lc_suspensions += 1
                            mtp_history_live_appended += _rl_lc_nacc + 1
                            mtp_history_tokens_since_materialize += _rl_lc_nacc + 1
                            event["accepted_depths"] = int(_rl_lc_nacc)
                            event["v3_lookup_chain"] = {
                                "source": str(_lc_prop.source),
                                "match_len": int(_lc_prop.match_len),
                                "block": len(_lc_block),
                                "accepted": int(_rl_lc_nacc),
                                "bonus_or_correction": _rl_lc_anchor,
                                "selected_before_draw": True,
                                "zero_gpu_draft_dispatches": True,
                                "round_program_native": bool(_rl_lc["native"]),
                                "time_s": float(_rl_lc["seconds"]),
                            }
                            logits, hidden = _rl_lc["logits"], _rl_lc["hidden"]
                            detach_capture_committed_state(len(tokens))
                            maybe_detach_dirty_state(len(tokens))
                            maybe_rebase_decode_state(len(tokens))
                            emit_round(event)
                            emit_new_tokens()
                            maybe_eval_state_roots(event, len(tokens))
                            emit_trace()
                            if _rl_lc_finished:
                                break
                            continue
                    _lc_T = 1 + len(_lc_block)
                    _lc_bank_route = (
                        compiled_verify_bank is not None
                        and not qwen4_fixed_m4_compiled_verify
                        and copy_bank_enabled
                    )
                    _lc_fixed_m4_replayed = False
                    if _lc_fixed_m4_widths and compiled_verify_bank is not None:
                        try:
                            compiled_verify_bank.reserve_fixed_m4_window(
                                cache,
                                committed_count=len(tokens) - 1,
                                window_tokens=_lc_T,
                            )
                        except FixedM4GrowthRefused as exc:
                            pending_primary = int(primary)
                            memory_stop = {**exc.receipt, "completion_tokens": len(tokens)}
                            event["memory_stop"] = memory_stop
                            emit_round(event)
                            break
                    if qsa_mtp_precompute_active:
                        precompute_and_stage_qsa_replay_caches(
                            cache,
                            window_tokens=_lc_T,
                        )
                    _lc_before = None
                    if not _lc_skip_verify_snapshot or not _ccopy_capture_lane:
                        started = time.perf_counter()
                        _lc_before = (
                            snapshot_untrimmable_cache_lazy(cache)
                            if family_capture_commit_active
                            else snapshot_untrimmable_cache(cache)
                        )
                        snapshot_time += time.perf_counter() - started
                    started_forward = time.perf_counter()
                    _lc_captures = None
                    _lc_scope = (
                        rt.model.verify_capture_scope()
                        if family_capture_commit_active
                        else contextlib.nullcontext()
                    )
                    _lc_ids = mx.array([[int(primary)] + _lc_block])
                    with (
                        _decode_trunk_scope(vision_splice),
                        row_stable_verify(sampler.temperature <= 0),
                        _lc_scope,
                    ):
                        event["verify_width"] = int(_lc_T)
                        if _lc_bank_route:
                            _lc_logits, _lc_hidden, _lc_captures = (
                                compiled_verify_bank.forward_ar_capture(
                                    _lc_ids,
                                    cache=cache,
                                    return_hidden=True,
                                    hidden_variant=base_hidden_variant,
                                    extended_window=True,
                                    committed_count=len(tokens) - 1,
                                )
                            )
                            event["verify_route"] = (
                                compiled_verify_bank.last_dispatch_route("v3_lookup_bank")
                            )
                        elif _lc_fixed_m4_widths and compiled_verify_bank is not None:
                            ensure_eager_window_capacity(cache, _lc_T)
                            _lc_compiled = compiled_verify_bank.replay_fixed_m4_copy_window(
                                _lc_ids,
                                widths=_lc_fixed_m4_widths,
                                host_input_ids=[int(primary), *_lc_block],
                                completion_tokens=tokens,
                                committed_count=len(tokens) - 1,
                                cache=cache,
                            )
                            if _lc_compiled is not None:
                                _lc_logits, _lc_hidden = _lc_compiled
                                _lc_fixed_m4_replayed = True
                                event["verify_route"] = (
                                    compiled_verify_bank.last_dispatch_route("v3_lookup_bank")
                                )
                            else:
                                event["verify_route"] = "v3_lookup_block"
                                _lc_logits, _lc_hidden = rt.forward_ar(
                                    _lc_ids,
                                    cache=cache,
                                    return_hidden=True,
                                    hidden_variant=base_hidden_variant,
                                )
                        else:
                            event["verify_route"] = "v3_lookup_block"
                            if compiled_verify_bank is not None:
                                compiled_verify_bank.reserve_fixed_m4_window(
                                    cache,
                                    committed_count=len(tokens) - 1,
                                    window_tokens=_lc_T,
                                )
                            ensure_eager_window_capacity(cache, _lc_T)
                            if verify_strategy in {"capture_commit", "graphbank_capture_commit"}:
                                _lc_logits, _lc_hidden, _lc_captures = rt.forward_ar_capture(
                                    _lc_ids,
                                    cache=cache,
                                    return_hidden=True,
                                    hidden_variant=base_hidden_variant,
                                    capture_backend=verify_core_backend,
                                )
                            else:
                                _lc_logits, _lc_hidden = rt.forward_ar(
                                    _lc_ids,
                                    cache=cache,
                                    return_hidden=True,
                                    hidden_variant=base_hidden_variant,
                                )
                    _lc_g_native = False
                    if constraint is not None:
                        _lc_accept, _lc_g_receipt = _v3_coordinator.apply_constraint_window_masks(
                            constraint,
                            _lc_logits,
                            _lc_block,
                            slot_id=0,
                            rope_delta=int(_dense_rope_delta or 0),
                            offset=len(prompt_ids) + len(tokens) - 1,
                            has_image_history=vision_splice is not None,
                            prefer_native_cb=_v3_native_grammar_cb,
                        )
                        _lc_g_native = bool(_lc_g_receipt.get("gpu_grammar_masked", False))
                        _v3_grammar_route_counts[str(_lc_g_receipt.get("route", "unknown"))] += 1
                    else:
                        _lc_accept = _lc_logits
                    _lc_tree = _V3SpeculativeTree.from_chain(
                        int(primary),
                        _lc_block,
                        proposal_source=_V3ProposalSource.LOOKUP_COPY,
                        is_copy=True,
                        selected_before_draw=True,
                        temperature=float(sampler.temperature),
                        top_p=float(sampler.top_p),
                        top_k=int(sampler.top_k),
                    )
                    _lc_rng_seed = int(rng.integers(0, 2**31 - 1)) if sampler.temperature > 0 else int(seed)
                    _lc_base_off = len(prompt_ids) + len(tokens) - 1
                    _lc_slot_in = _V3RoundSlotInput(
                        slot_id=0,
                        generation=step + 1,
                        width=int(_lc_T),
                        kept_count=int(_lc_T),
                        offset=_lc_base_off,
                        committed_base_offset=_lc_base_off,
                        rope_delta=int(_dense_rope_delta or 0),
                        max_output_tokens=int(max_tokens),
                        emitted_tokens=len(tokens),
                        sampled=bool(sampler.temperature > 0),
                        has_grammar=constraint is not None,
                        has_image_history=vision_splice is not None,
                        lookup_copy_active=True,
                        rng=_V3RngCounter(seed=_lc_rng_seed, position=len(tokens), draw=0),
                    )
                    _lc_res = _v3_verifier.verify_tree(
                        _lc_tree,
                        _lc_accept[0],
                        _lc_slot_in,
                        sampler,
                        stop_token_ids=frozenset(int(t) for t in stop_token_ids),
                        omit_bonus=_omit_bonus_enabled,
                    )
                    _record_v3_verify_telemetry(_lc_res, source_name="lookup_copy")
                    elapsed_verify = time.perf_counter() - started_forward
                    verify_forward_time += elapsed_verify
                    verify_time += elapsed_verify
                    target_time += elapsed_verify
                    verify_calls += 1
                    _record_bank_round_coverage(
                        route=str(event.get("verify_route", "v3_lookup_block")),
                        used_bank=bool(_lc_bank_route or _lc_fixed_m4_replayed),
                        proposal_source="lookup_copy",
                        grammar_masked_native=_lc_g_native,
                    )
                    _lc_acc = [int(t) for t in _lc_res.accepted_tokens]
                    # Clamp accepted drafts at first stop token and remaining max_tokens
                    # BEFORE committing cache so cache offset never overshoots emitted tokens.
                    _lc_room = max(0, int(max_tokens) - len(tokens))
                    if len(_lc_acc) > _lc_room:
                        _lc_acc = _lc_acc[:_lc_room]
                    _lc_stop_idx = next(
                        (i for i, t in enumerate(_lc_acc) if _is_stop(int(t), stop_token_ids)),
                        None,
                    )
                    if _lc_stop_idx is not None:
                        _lc_acc = _lc_acc[: _lc_stop_idx + 1]
                    _lc_nacc = len(_lc_acc)
                    _lc_m = _lc_nacc + 1
                    _lc_ok = True
                    if _lc_captures is not None and _lc_nacc < len(_lc_block):
                        from .gdn_capture import commit_captured_prefix

                        started_commit = time.perf_counter()
                        _lc_ok = commit_captured_prefix(
                            cache, _lc_captures, keep_tokens=_lc_m, verified_tokens=_lc_T
                        )
                        capture_commit_time += time.perf_counter() - started_commit
                    elif family_capture_commit_active:
                        started_commit = time.perf_counter()
                        _lc_ok = rt.model.commit_verified_window(
                            cache,
                            _lc_before.states if _lc_before is not None else None,
                            keep_tokens=_lc_m,
                            verified_tokens=_lc_T,
                        )
                        capture_commit_time += time.perf_counter() - started_commit
                    elif _lc_nacc < len(_lc_block):
                        started_trim = time.perf_counter()
                        if _lc_before is not None:
                            _lc_ok = trim_verified_window_to_prefix(
                                cache, _lc_before, verified_tokens=_lc_T, keep_tokens=_lc_m
                            )
                        else:
                            _lc_ok = trim_verified_window_without_snapshot(
                                cache, verified_tokens=_lc_T, keep_tokens=_lc_m
                            )
                        if _lc_ok:
                            commit_time += time.perf_counter() - started_trim
                    if not _lc_ok:
                        if _lc_before is None:
                            raise RuntimeError(
                                "v3 lookup chain: commit failed without verify snapshot"
                            )
                        started_rollback = time.perf_counter()
                        rollback_after_verify(cache, _lc_before, verified_tokens=_lc_T)
                        rollback_time += time.perf_counter() - started_rollback
                        started = time.perf_counter()
                        with (
                            _decode_trunk_scope(vision_splice),
                            row_stable_verify(sampler.temperature <= 0),
                        ):
                            _lc_l2, _lc_h2 = rt.forward_ar(
                                mx.array([[int(primary)]]),
                                cache=cache,
                                return_hidden=True,
                                hidden_variant=base_hidden_variant,
                            )
                        _eval(_lc_l2, _lc_h2)
                        repair_time += time.perf_counter() - started
                        logits = _lc_l2[:, -1, :]
                        hidden = _lc_h2[:, -1:, :]
                        _v3_lookup_active = False
                        _lc_disabled_reason = "no_per_position_commit"
                        event["v3_lookup_chain"] = {"disabled": "no_per_position_commit"}
                        emit_round(event)
                        continue
                    tokens.extend(_lc_acc)
                    _lc_finished = _lc_stop_idx is not None
                    if _lc_finished:
                        stop_origin = "lookup_copy"
                    _lc_next_tok: int | None = None
                    # v3_verifier stores the drawn bonus/correction in bonus_token_id
                    # even when it hits EOS or max_tokens (where pending_input_token_id
                    # is intentionally None); check bonus_token_id first so final/EOS
                    # tokens are never silently dropped.
                    _lc_raw_next = (
                        _lc_res.commit.bonus_token_id
                        if _lc_res.commit.bonus_token_id is not None
                        else _lc_res.commit.pending_input_token_id
                    )
                    _lc_cand_next = -1 if _lc_raw_next is None else int(_lc_raw_next)
                    if (
                        not _lc_finished
                        and _lc_cand_next >= 0
                        and len(tokens) < max_tokens
                    ):
                        if constraint is None or (
                            constraint.validate_prefix([*_lc_acc, _lc_cand_next])
                            == len(_lc_acc) + 1
                        ):
                            _lc_next_tok = _lc_cand_next
                            tokens.append(_lc_next_tok)
                            pending_primary = _lc_next_tok
                            if _lc_nacc == len(_lc_block):
                                bonus_tokens += 1
                            else:
                                correction_tokens += 1
                            if _is_stop(_lc_next_tok, stop_token_ids):
                                _lc_finished = True
                                stop_origin = (
                                    "bonus"
                                    if _lc_nacc == len(_lc_block)
                                    else "residual_correction"
                                )
                    _lookup_slot.record_verification(
                        _lc_acc,
                        bonus_token=_lc_next_tok,
                        rejected_count=max(0, len(_lc_block) - _lc_nacc),
                    )
                    _lookup_synced_len = len(tokens)
                    _lc_rounds += 1
                    _lc_drafted += len(_lc_block)
                    _lc_accepted += _lc_nacc
                    _lc_zero_draft_dispatches += 1
                    if _lc_prop.source == "self":
                        _lc_self_hits += 1
                    else:
                        _lc_prompt_hits += 1
                    _lc_ema = 0.7 * _lc_ema + 0.3 * (_lc_nacc / len(_lc_block))
                    _lc_seen += 1
                    if _lc_nacc / len(_lc_block) >= 0.5:
                        _lc_backoff = 64
                    if _lc_seen >= 3 and _lc_ema < 0.35:
                        _lc_suspend_until = len(tokens) + _lc_backoff
                        _lc_backoff = min(_lc_backoff * 2, 4096)
                        _lc_ema, _lc_seen = 0.5, 0
                        _lc_suspensions += 1
                    event["accepted_depths"] = int(_lc_nacc)
                    event["v3_lookup_chain"] = {
                        "source": str(_lc_prop.source),
                        "match_len": int(_lc_prop.match_len),
                        "block": len(_lc_block),
                        "accepted": int(_lc_nacc),
                        "bonus_or_correction": _lc_next_tok,
                        "selected_before_draw": True,
                        "zero_gpu_draft_dispatches": True,
                        "time_s": float(elapsed_verify),
                    }
                    if _mtp_history_uses_committed_cache(mtp_history_policy) and mtp_cache is not None:
                        _lc_committed_toks = [int(primary)] + _lc_acc
                        _lc_hiddens = mx.concatenate(
                            [hidden, _lc_hidden[:, : len(_lc_acc), :]], axis=1
                        )
                        draft_time += append_mtp_history(
                            mtp_cache, _lc_hiddens, _lc_committed_toks
                        )
                    logits = _lc_logits[:, _lc_m - 1, :]
                    hidden = _lc_hidden[:, _lc_m - 1 : _lc_m, :]
                    emit_round(event)
                    emit_new_tokens()
                    if _lc_finished:
                        break
                    continue
        if (
            _round_lane is not None
            and 1 <= cycle_depth <= _round_program.MAX_ROUND_DEPTH
            and len(tokens) < max_tokens
            and not _steer_active
            and _cc_src_idx is None
            and mtp_cache is not None
            and _mtp_history_uses_committed_cache(mtp_history_policy)
            # The program drafts from the compact table (its head and its
            # chain plan were taken at admission). While the compact-table
            # guard has this request on the full head, the stock round drafts
            # from that head, so it serves the round.
            and not (_vocab_guard is not None and _vocab_guard.full)
        ):
            if _pending_mtp_advance is not None and mtp_cache is mtp_history_cache:
                draft_time += flush_pending_mtp_advance(mtp_cache)
            _rl_rotary = _mtp_position_offset(
                _mtp_cache_offset(mtp_cache) or 0,
                mode=mtp_position_mode,
                cap=mtp_position_cap,
                period=mtp_position_period,
                base=mtp_position_base,
            )
            # Reuse the live speculative_depth native program on max_tokens tail
            # rounds (avoiding one-off width=1/2 program compilations) while
            # clamping emitted output via max_new_tokens_remaining.
            _rl_depth = (
                int(speculative_depth)
                if (
                    _rl_allow_tail_full_depth
                    and cycle_depth < speculative_depth
                    and max_tokens - len(tokens) < speculative_depth
                )
                else int(cycle_depth)
            )
            _rl = _round_lane.round(
                cache,
                mtp_cache,
                hidden,
                int(primary),
                committed_count=len(tokens) - 1,
                stop=lambda token: _is_stop(token, stop_token_ids),
                exact=sampler.temperature <= 0,
                rng=rng,
                depth=_rl_depth,
                max_new_tokens_remaining=max_tokens - len(tokens),
                rope_delta=_dense_rope_delta,
                draft_rotary_offset=_rl_rotary,
            )
            if _rl is not None:
                # The round is committed (target, draft history): the stock
                # accept loop's bookkeeping for the same outcome.
                _rl_drafts, _rl_accepted = _rl["drafts"], _rl["accepted"]
                verify_calls += 1
                verify_time += _rl["seconds"]
                verify_forward_time += _rl["seconds"]
                _add_timing(event, "round_program", _rl["seconds"])
                event["verify_route"] = "round_program"
                event["round_program"] = {"native": bool(_rl["native"])}
                _round_coverage.record_round(
                    native=bool(_rl["native"]),
                    route="round_program",
                    decline_reason=_rl.get("mlx_reason"),
                    proposal_source="lookup_copy" if _rl.get("lookup_copy") else "mtp",
                    rope_delta_active=_rl.get("rope_delta") is not None,
                )
                for _rl_index, _rl_token in enumerate(_rl_drafts):
                    drafted += 1
                    drafted_by_depth[_rl_index] += 1
                    event["drafts"].append(
                        {
                            "depth": _rl_index + 1,
                            "token": int(_rl_token),
                            "draft_core": "round-program",
                            "accepted": _rl_index < _rl_accepted,
                        }
                    )
                for _rl_index in range(_rl_accepted):
                    accepted += 1
                    accepted_by_depth[_rl_index] += 1
                event["accepted_depths"] = _rl_accepted
                _rl_committed = [int(primary), *_rl_drafts[:_rl_accepted]]
                tokens.extend(_rl_drafts[:_rl_accepted])
                _rl_correction = _rl_accepted < len(_rl_drafts)
                if _rl_correction:
                    rejected += 1
                    if _rl["anchor"] is not None:
                        correction_tokens += 1
                    event["rejected_at_depth"] = _rl_accepted + 1
                elif _rl["anchor"] is not None:
                    bonus_tokens += 1
                mtp_history_live_appended += _rl_accepted
                mtp_history_tokens_since_materialize += _rl_accepted
                logits, hidden = _rl["logits"], _rl["hidden"]
                detach_capture_committed_state(len(tokens))
                maybe_detach_dirty_state(len(tokens))
                maybe_rebase_decode_state(len(tokens))
                if _rl["anchor"] is not None:
                    _rl_anchor = int(_rl["anchor"])
                    tokens.append(_rl_anchor)
                    pending_primary = _rl_anchor
                    event["bonus_token" if not _rl_correction else "pending_primary"] = _rl_anchor
                    emit_new_tokens()
                    maybe_eval_state_roots(event, len(tokens))
                    emit_round(event)
                    emit_trace()
                    if _is_stop(_rl_anchor, stop_token_ids):
                        stop_origin = _stop_origin_for_committed(
                            [*_rl_committed, _rl_anchor],
                            stop_token_ids,
                            has_correction=_rl_correction,
                        ) if _rl_correction else "bonus"
                        break
                else:
                    emit_new_tokens()
                    maybe_eval_state_roots(event, len(tokens))
                    emit_round(event)
                    emit_trace()
                continue
        draft_hidden = hidden
        next_token = primary
        device_draft_token = None

        # Copy-streak draft substitution: propose the prompt continuation as
        # this cycle's depth-1 draft and skip MTP head compute entirely.  The
        # compiled route keeps its device-draft contract (no substitution).
        _cc_draft_source_token: int | None = None
        if (
            _cc_src_idx is not None
            and a3b_target_prefix_route is None
            and cycle_depth == 1
        ):
            _cc_draft_source_token = int(prompt_ids[_cc_src_idx])
            _cc_streak_drafted += 1
            _cc_streak_outstanding += 1
            ccopy_drafted += 1

        used_device_d2_core = False
        device_d2_eligible = (
            _cc_draft_source_token is None
            and draft_core == "device-d2"
            and cycle_depth == 2
            and speculative_depth == 2
            and mtp_cache_policy == "persistent"
            and mtp_history_policy == "cycle"
            and draft_sampler.temperature <= 0
            and draft_margin_threshold is None
            and adaptive_policy is None
            and mtp_corrector is None
            and not online_hidden_enabled
            and not online_correction_cache
            and qsa_mtp_outer_device_core_supported(mtp_cache)
        )
        if device_d2_eligible:
            try:
                if device_d2_core is None:
                    compile_started = time.perf_counter()
                    with _unwrap_c2f_full_head_scope(rt):
                        device_d2_core = _make_device_d2_draft_core(
                            rt,
                            draft_hidden,
                            mx.array([[primary]]),
                            mtp_hidden_variant=mtp_hidden_variant,
                            rope_delta=_dense_draft_rope_delta(_dense_mrope_request),
                        )
                    elapsed_compile = time.perf_counter() - compile_started
                    device_d2_compile_time += elapsed_compile
                    draft_time += elapsed_compile
                    _add_timing(event, "draft_core_compile", elapsed_compile)
                    event["draft_core_compile"] = {
                        "kind": "device-d2",
                        "mtp_cache_promoted": int(device_d2_core["promoted"]),
                        "promotion_failures": dict(
                            device_d2_core["promotion_failures"]
                        ),
                    }
                started = time.perf_counter()
                draft_tokens = _run_device_d2_draft_core(
                    device_d2_core,
                    draft_hidden,
                    int(primary),
                )
                elapsed_draft = time.perf_counter() - started
                draft_time += elapsed_draft
                device_d2_calls += 1
                used_device_d2_core = True
                for depth_index, draft_token in enumerate(draft_tokens):
                    draft_probs.append(
                        SparseDistribution.one_hot(
                            draft_token,
                            int(logits.shape[-1]),
                        )
                        if sampler.temperature > 0
                        else None
                    )
                    drafted += 1
                    drafted_by_depth[depth_index] += 1
                    event["drafts"].append(
                        {
                            "depth": depth_index + 1,
                            "token": int(draft_token),
                            "timing_s": {
                                "draft": elapsed_draft
                                if depth_index == len(draft_tokens) - 1
                                else 0.0,
                            },
                            "mtp_corrector": None,
                            "draft_core": "device-d2",
                        }
                    )
                next_token = draft_tokens[-1]
            except Exception as exc:
                device_d2_fallbacks += 1
                event["draft_core_error"] = repr(exc)
                used_device_d2_core = False

        if not used_device_d2_core:
            if draft_core == "device-d2" and not device_d2_eligible:
                device_d2_fallbacks += 1
                event["draft_core_fallback"] = {
                    "requested": "device-d2",
                    "reason": "ineligible_contract",
                }

        used_device_core = used_device_d2_core
        a3b_k2 = (
            a3b_target_prefix_route is not None
            and int(getattr(a3b_target_prefix_route, "speculative_depth", 1)) == 2
        )
        if a3b_k2 and not used_device_core:
            # k=2 compiled path: produce the two chained greedy MTP drafts
            # [d1, d2] on-device (one host sync) BEFORE the draft loop, then
            # skip the loop (used_device_core).  d2 chains from d1's hidden --
            # the same single-module recurrence characterized for a2~0.45; we
            # measure the 3-row verify cost, and commits stay target-argmax so
            # the greedy stream is byte-exact vs generate_ar regardless of a2.
            k2_started = time.perf_counter()
            if compiled_k2_d2_core is None:
                with _unwrap_c2f_full_head_scope(rt):
                    compiled_k2_d2_core = _make_device_d2_draft_core(
                        rt,
                        draft_hidden,
                        mx.array([[primary]]),
                        mtp_hidden_variant=mtp_hidden_variant,
                        rope_delta=_dense_draft_rope_delta(_dense_mrope_request),
                    )
            _k2_drafts = _run_device_d2_draft_core(
                compiled_k2_d2_core, draft_hidden, int(primary)
            )
            draft_time += time.perf_counter() - k2_started
            draft_tokens = [int(_k2_drafts[0]), int(_k2_drafts[1])]
            draft_probs = [None, None]
            for _k2_depth, _k2_tok in enumerate(draft_tokens):
                drafted += 1
                drafted_by_depth[_k2_depth] += 1
                event["drafts"].append(
                    {
                        "depth": _k2_depth + 1,
                        "token": _k2_tok,
                        "timing_s": {"draft": 0.0},
                        "mtp_corrector": None,
                        "draft_core": "compiled-k2-d2",
                    }
                )
            next_token = draft_tokens[-1]
            used_device_core = True
        if _cc_draft_source_token is not None:
            # Copy streak owns this cycle's draft: one host token, no MTP
            # forward.  The accept path is draft-source-agnostic (the
            # accepted token is always the pre-sampled target id).
            draft_tokens = [int(_cc_draft_source_token)]
            draft_probs = [None]
            next_token = int(_cc_draft_source_token)
            used_device_core = True  # skip the host MTP drafting loop below
            event["drafts"].append(
                {
                    "depth": 1,
                    "token": int(_cc_draft_source_token),
                    "timing_s": {"draft": 0.0},
                    "mtp_corrector": None,
                    "draft_core": "context_copy",
                }
            )
        elif not used_device_core and draft_core == "device":
            device_core_eligible = (
                2 <= cycle_depth <= 5
                and cycle_depth == speculative_depth
                and mtp_cache is not None
                and _mtp_history_uses_committed_cache(mtp_history_policy)
                and draft_margin_threshold is None
                and adaptive_policy is None
                and mtp_corrector is None
                and mtp_topk_reranker is None
                and not adapter_ensemble_q
                and not online_hidden_enabled
                and not correction_cache_enabled
                and not target_prefix_verify
                and qsa_mtp_outer_device_core_supported(mtp_cache)
                and (
                    draft_sampler.temperature <= 0
                    or 0 < draft_sampler.top_k <= _DEVICE_CORE_MAX_TOP_K
                )
            )
            if device_core_eligible:
                if _pending_mtp_advance is not None and mtp_cache is mtp_history_cache:
                    draft_time += flush_pending_mtp_advance(mtp_cache)
                try:
                    live_signature = _device_core_state_signature(mtp_cache)
                    core_current = (
                        device_core is not None
                        and int(device_core["depth"]) == int(cycle_depth)
                        and device_core["state_signature"] == live_signature
                    )
                    if (
                        not core_current
                        and device_core is not None
                        and os.environ.get("MTPLX_DEVICE_CORE_DEBUG")
                    ):
                        stored = device_core["state_signature"]
                        diffs = [
                            (i, stored[i] if i < len(stored) else None,
                             live_signature[i] if i < len(live_signature) else None)
                            for i in range(max(len(stored), len(live_signature)))
                            if (stored[i] if i < len(stored) else None)
                            != (live_signature[i] if i < len(live_signature) else None)
                        ]
                        print(
                            f"[device-core] signature diff ({len(diffs)} leaves): "
                            f"{diffs[:4]}",
                            file=sys.stderr,
                            flush=True,
                        )
                    if not core_current:
                        compile_started = time.perf_counter()
                        with _unwrap_c2f_full_head_scope(rt):
                            device_core = _make_device_draft_core(
                                rt,
                                draft_hidden,
                                mx.array([[primary]]),
                                mtp_hidden_variant=mtp_hidden_variant,
                                depth=cycle_depth,
                                mtp_cache=mtp_cache,
                                draft_sampler=draft_sampler,
                                seed=int(rng.integers(0, 2**31 - 1)),
                                rope_delta=_dense_draft_rope_delta(_dense_mrope_request),
                            )
                        elapsed_compile = time.perf_counter() - compile_started
                        device_core_compile_time += elapsed_compile
                        draft_time += elapsed_compile
                        _add_timing(event, "draft_core_compile", elapsed_compile)
                        event["draft_core_compile"] = {
                            "kind": "device",
                            "depth": int(cycle_depth),
                            "mtp_cache_promoted": int(device_core["promoted"]),
                            "promotion_failures": dict(
                                device_core["promotion_failures"]
                            ),
                        }
                    started = time.perf_counter()
                    core_tokens, core_qs = _run_device_draft_core(
                        device_core,
                        draft_hidden,
                        int(primary),
                        seed=int(rng.integers(0, 2**31 - 1)),
                    )
                    elapsed_draft = time.perf_counter() - started
                    draft_time += elapsed_draft
                    device_core_calls += 1
                    draft_tokens = list(core_tokens)
                    for depth_index, (draft_token, draft_q) in enumerate(
                        zip(core_tokens, core_qs)
                    ):
                        draft_probs.append(
                            draft_q if sampler.temperature > 0 else None
                        )
                        drafted += 1
                        drafted_by_depth[depth_index] += 1
                        event["drafts"].append(
                            {
                                "depth": depth_index + 1,
                                "token": int(draft_token),
                                "timing_s": {
                                    "draft": elapsed_draft
                                    if depth_index == len(core_tokens) - 1
                                    else 0.0,
                                },
                                "mtp_corrector": None,
                                "draft_core": "device",
                            }
                        )
                    next_token = draft_tokens[-1]
                    used_device_core = True
                except Exception as exc:
                    device_core_fallbacks += 1
                    event["draft_core_error"] = repr(exc)
                    used_device_core = False
            else:
                device_core_fallbacks += 1
                event["draft_core_fallback"] = {
                    "requested": "device",
                    "reason": "ineligible_contract",
                }
        # Greedy on-device draft chain (#313 port, default OFF pending our
        # ABBA): under double-greedy (draft AND target temp<=0) with the
        # persistent committed-history cache, the per-depth host round-trip
        # (argmax(row).item() to feed the next depth) is pure sync latency —
        # chain the argmax on-device and materialize all depths in ONE eval.
        # The guard reproduces every stock-loop feature this fast path cannot
        # express; any of them active falls through to the stock loop
        # unchanged. Byte-identity is gated by the trio unit gates before the
        # knob may default on. Duplicates ~40 lines of the stock loop below —
        # keep the two in sync (and see the stock loop's own comment).
        _greedy_chain_used = False
        # Sampled on-device draft chain (MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN): the
        # device predicts each depth's host draw so the next depth chains
        # without a sync; one eval per round, then the host re-derives every
        # distribution and pick with the serial reader's own arithmetic and
        # the uniforms it drew before the round.  A prediction the host does
        # not confirm cuts the chain at that depth (MTP cache rolled back to
        # the recorded offset) and the rest of the round runs serially on the
        # already drawn uniforms, so tokens, proposals and the generator
        # stream are those of the serial compact-row reader for every seed.
        # See mtplx/qwen4_draft_device_chain.py.
        _sampled_chain_next_depth = 0
        if (
            _sampled_chain_plan is not None
            and not used_device_core
            and cycle_depth > 0
            and _cc_draft_source_token is None
            and not _steer_active
            and mtp_cache is not None
        ):
            _sc_started = time.perf_counter()
            # The head this round's draft steps read: the request's shortlist
            # when it is on and large enough, else the plan's own.
            _sc_plan = (
                _sampled_chain_plan
                if _draft_shortlist_state is None
                else _draft_shortlist_state.plan(tokens)
            )
            _sc_pipeline = _qwen4_sampled_chain.pipeline_enabled()
            # A long context's draft-head cache: a depth goes to the GPU after the
            # one before it finished, so its writes land in place instead of
            # copying the whole cache (qwen4_draft_device_chain.writes_wait).
            _sc_wait_in_place = _sc_pipeline and _qwen4_sampled_chain.writes_wait(
                mtp_cache
            )
            # Only the fixed-M4 replay opens with a host row gather to warm.
            _sc_prefetch = (
                getattr(compiled_verify_bank, "prefetch_fixed_m4_aux", None)
                if _sc_pipeline and qwen4_fixed_m4_compiled_verify
                else None
            )
            _sc_uniforms = [float(rng.random()) for _ in range(cycle_depth)]
            _sc_tok = mx.array([[int(next_token)]])
            _sc_hidden = draft_hidden
            _sc_supports: list[tuple[mx.array, mx.array, mx.array]] = []
            _sc_predicted: list[mx.array] = []
            _sc_hiddens: list[mx.array] = []
            _sc_offsets: list[int | None] = []
            _sc_cache_offsets: list[int] = []
            # The round's own choice of depth (MTPLX_QWEN4_DRAFT_DEPTH_GATE, off by
            # default; qwen4_draft_device_chain.depth_gate): the pipelined chain
            # issues two drafts, and each later one once the draft two before it
            # is read and the draft head has been sure enough so far. Without a
            # threshold every draft is issued before the first is read, as before.
            _sc_issue_to = (
                cycle_depth
                if _sampled_chain_gate is None or not _sc_pipeline
                else min(cycle_depth, 2)
            )
            _sc_issued = 0
            _sc_confidence = 1.0
            _sc_first_top = None
            _sc_gate_open = _sc_issue_to < cycle_depth
            _sc_window = [int(next_token)]
            _sc_source = int(next_token)
            _sc_cut = False
            _sc_depth = 0
            _sc_used_native_prog = False
            if (
                _qwen4_draft_prog_enabled
                and _sc_issue_to == cycle_depth
                and _draft_shortlist_state is None
                and not _vocab_guard_applied_full
            ):
                _dp_key = (int(cycle_depth), id(_sc_plan))
                _dp_prog = _qwen4_draft_prog_cache.get(_dp_key)
                if _dp_prog is None and _dp_key not in _qwen4_draft_prog_cache:
                    _dp_prog = _qwen4_draft_program.for_request(
                        rt,
                        depth=int(cycle_depth),
                        draft_sampler=draft_sampler,
                        chain_plan=_sc_plan,
                    )
                    _qwen4_draft_prog_cache[_dp_key] = _dp_prog
                if _dp_prog is not None:
                    _dp_offsets = [
                        mtp_position_offset_for_cache(mtp_cache, j)
                        for j in range(cycle_depth)
                    ]
                    if _sc_prefetch is not None:
                        _sc_prefetch(
                            _sc_window,
                            completion_tokens=tokens,
                            committed_count=len(tokens) - 1,
                        )
                    _adv_pending = _pending_mtp_advance
                    _adv_toks = None if _adv_pending is None else _adv_pending.tokens
                    _adv_win = (
                        _adv_pending.full_window
                        if (_adv_pending is not None and not live_output_detach_enabled)
                        else None
                    )
                    _adv_hid = (
                        None
                        if (_adv_pending is None or _adv_win is not None)
                        else _adv_pending.hidden
                    )
                    _dp_res = _dp_prog.run_chain(
                        _sc_hidden,
                        int(next_token),
                        mtp_cache,
                        uniforms=_sc_uniforms,
                        committed=len(tokens),
                        rope_delta=fixed_m4_rope_delta,
                        advance_hidden=_adv_hid,
                        advance_tokens=_adv_toks,
                        hidden_window=_adv_win,
                    )
                    if _dp_res is not None:
                        _pending_mtp_advance = None
                        if mtp_cache is mtp_history_cache:
                            mtp_history_live_appended += _dp_res.advanced_rows
                        _sc_used_native_prog = True
                        _dp_label = (
                            "qwen4-draft-native"
                            if _dp_res.native_used
                            else "qwen4-draft-compiled"
                        )
                        for _dp_i, (_dp_tok, _dp_dist, _dp_hid) in enumerate(
                            zip(_dp_res.tokens, _dp_res.distributions, _dp_res.hiddens)
                        ):
                            if _sampled_chain_gate is not None and _dp_dist is not None:
                                _sc_top = _qwen4_sampled_chain.top_probability(_dp_dist)
                                _sc_confidence *= _sc_top
                                if _dp_i == 0:
                                    _sc_first_top = _sc_top
                            draft_tokens.append(int(_dp_tok))
                            draft_probs.append(_dp_dist)
                            draft_hidden_for_update.append(_dp_hid)
                            draft_hidden_update_keys.append(
                                (_dp_i + 1, _sc_source)
                                if online_hidden_corrector_key == "token"
                                else _dp_i + 1
                            )
                            drafted += 1
                            drafted_by_depth[_dp_i] += 1
                            _dp_ev = {
                                "depth": _dp_i + 1,
                                "token": int(_dp_tok),
                                "timing_s": {"draft": 0.0},
                                "mtp_corrector": None,
                                "draft_core": _dp_label,
                            }
                            if _dp_offsets[_dp_i] is not None:
                                _dp_ev["position_offset"] = int(_dp_offsets[_dp_i])
                            event["drafts"].append(_dp_ev)
                            draft_hidden = _dp_hid
                            next_token = int(_dp_tok)
                            _sc_source = int(_dp_tok)
                            _sc_window.append(int(_dp_tok))
                            _sampled_chain_next_depth = _dp_i + 1
                        if _sc_prefetch is not None:
                            _sc_prefetch(
                                _sc_window,
                                completion_tokens=tokens,
                                committed_count=len(tokens) - 1,
                            )
                        _sc_hidden = draft_hidden
                        if _dp_res.cut_at is not None:
                            _sc_cut = True
            if not _sc_used_native_prog and _pending_mtp_advance is not None and mtp_cache is mtp_history_cache:
                draft_time += flush_pending_mtp_advance(mtp_cache)
            if (
                not _sc_used_native_prog
                and _sc_issue_to == cycle_depth
                and cycle_depth > 1
                and not _sc_wait_in_place
            ):
                from .kernels import proposal_chain
                positions = [mtp_position_offset_for_cache(mtp_cache, j) for j in range(cycle_depth)]
                start = _mtp_cache_offset(mtp_cache)
                proposals = proposal_chain.run(rt, _sc_plan, _sc_hidden, _sc_tok, mtp_cache,
                                               _sc_uniforms, positions, mtp_hidden_variant)
                if proposals is not None:
                    _sc_supports = [tuple(row[:3]) for row in proposals]
                    _sc_predicted = [row[3] for row in proposals]
                    _sc_hiddens = [row[4] for row in proposals]
                    _sc_offsets = positions
                    _sc_cache_offsets = list(range(start, start + cycle_depth))
                    _sc_hidden = _sc_hiddens[-1]
                    _sc_issued = cycle_depth
            while not _sc_used_native_prog:
                while _sc_issued < _sc_issue_to:
                    _sc_cache_offsets.append(_mtp_cache_offset(mtp_cache))
                    _sc_offset = mtp_position_offset_for_cache(mtp_cache)
                    _sc_offsets.append(_sc_offset)
                    _sc_logits, _sc_hidden_next = rt.draft_mtp(
                        _sc_hidden,
                        _sc_tok,
                        mtp_cache=mtp_cache,
                        return_hidden=True,
                        mtp_hidden_variant=mtp_hidden_variant,
                        mtp_depth=_sc_issued + 1,
                        position_offset=_sc_offset,
                    )
                    _sc_support = _qwen4_sampled_chain.device_support(
                        _sc_plan, _sc_logits
                    )
                    _sc_token = _qwen4_sampled_chain.device_predict(
                        _sc_plan,
                        *_sc_support,
                        mx.array(_sc_uniforms[_sc_issued], dtype=mx.float32),
                    )
                    _sc_supports.append(_sc_support)
                    _sc_predicted.append(_sc_token)
                    _sc_tok = _sc_token.reshape(1, 1).astype(mx.int32)
                    _sc_hidden = _sc_hidden_next[:, -1:, :]
                    _sc_hiddens.append(_sc_hidden)
                    if _sc_pipeline:
                        if _sc_wait_in_place and _sc_issued > 0:
                            # Built while the depth before it ran; handed over once
                            # that one finished, so nothing still running holds the
                            # buffers this depth writes.
                            _eval(
                                *_sc_supports[_sc_issued - 1],
                                _sc_predicted[_sc_issued - 1],
                                _sc_hiddens[_sc_issued - 1],
                            )
                            _qwen4_sampled_chain.note_wait()
                        # Hand this depth to the GPU now; the next depth is built
                        # while it runs.
                        mx.async_eval(*_sc_support, _sc_token, _sc_hidden)
                    _sc_issued += 1
                if _sc_depth == 0:
                    if _sc_pipeline:
                        # The verify window opens with the primary, known already:
                        # warm its n-gram rows under the GPU's draft steps.
                        if _sc_prefetch is not None:
                            _sc_prefetch(
                                _sc_window,
                                completion_tokens=tokens,
                                committed_count=len(tokens) - 1,
                            )
                    else:
                        _eval(
                            *[_sc_array for _sc_s in _sc_supports for _sc_array in _sc_s],
                            *_sc_predicted,
                            _sc_hidden,
                        )
                if _sc_depth >= _sc_issued:
                    break
                if _sc_pipeline:
                    # Wait for this depth only; later depths keep running.
                    _eval(*_sc_supports[_sc_depth], _sc_predicted[_sc_depth])
                _sc_local, _sc_vals, _sc_probs = _sc_supports[_sc_depth]
                _sc_q = _qwen4_sampled_chain.host_distribution(
                    _sc_plan,
                    np.asarray(_sc_local),
                    np.asarray(_sc_vals),
                    np.asarray(_sc_probs),
                )
                if _sc_q is None:
                    # No finite positive mass: the same hard failure the
                    # serial reader raises, never a guessed token.
                    raise non_finite_logits_error(
                        np.asarray(_sc_probs), "sampled draft chain"
                    )
                _sc_host_token = _qwen4_sampled_chain.host_pick(
                    _sc_q, _sc_uniforms[_sc_depth]
                )
                if _sampled_chain_gate is not None:
                    # The distribution's shape, never the drawn token's own
                    # probability (see depth_gate on why that matters).
                    _sc_top = _qwen4_sampled_chain.top_probability(_sc_q)
                    _sc_confidence *= _sc_top
                    if _sc_depth == 0:
                        _sc_first_top = _sc_top
                draft_tokens.append(_sc_host_token)
                draft_probs.append(_sc_q)
                draft_hidden_for_update.append(_sc_hiddens[_sc_depth])
                draft_hidden_update_keys.append(
                    (_sc_depth + 1, _sc_source)
                    if online_hidden_corrector_key == "token"
                    else _sc_depth + 1
                )
                drafted += 1
                drafted_by_depth[_sc_depth] += 1
                _sc_event = {
                    "depth": _sc_depth + 1,
                    "token": int(_sc_host_token),
                    "timing_s": {"draft": 0.0},
                    "mtp_corrector": None,
                    "draft_core": "sampled-chain",
                }
                if _sc_offsets[_sc_depth] is not None:
                    _sc_event["position_offset"] = int(_sc_offsets[_sc_depth])
                if _sampled_chain_gate is not None:
                    _sc_event["top_probability"] = _sc_top
                event["drafts"].append(_sc_event)
                draft_hidden = _sc_hiddens[_sc_depth]
                next_token = _sc_host_token
                _sc_source = int(_sc_host_token)
                _sampled_chain_next_depth = _sc_depth + 1
                if _sc_pipeline and _sc_prefetch is not None:
                    _sc_window.append(int(_sc_host_token))
                    _sc_prefetch(
                        _sc_window,
                        completion_tokens=tokens,
                        committed_count=len(tokens) - 1,
                    )
                if _sc_host_token != int(_sc_predicted[_sc_depth].item()):
                    # Every later forward consumed the device's token, not
                    # this one: drop their MTP-cache rows and finish serially.
                    if _sc_depth + 1 < _sc_issued:
                        _rollback_mtp_cache(
                            mtp_cache, _sc_cache_offsets[_sc_depth + 1]
                        )
                    _sc_cut = True
                    break
                _sc_depth += 1
                if _sc_gate_open and _sc_issue_to == _sc_depth + 1:
                    # One draft is running ahead of the one just read: issue the
                    # next while it runs, or stop the round's chain here.
                    if _sc_confidence >= _sampled_chain_gate:
                        _sc_issue_to += 1
                        _sc_gate_open = _sc_issue_to < cycle_depth
                    else:
                        _sc_gate_open = False
            if _sc_pipeline and not _sc_cut:
                _eval(_sc_hidden)
            if _sc_cut:
                _sampled_chain_cuts += 1
                event["sampled_chain_cut_depth"] = _sampled_chain_next_depth + 1
                while _sc_gate_open:
                    # The serial tail has no draft running ahead: the gate's
                    # remaining choices are made here, on the drafts read.
                    if _sc_confidence >= _sampled_chain_gate:
                        _sc_issue_to += 1
                        _sc_gate_open = _sc_issue_to < cycle_depth
                    else:
                        _sc_gate_open = False
                while _sampled_chain_next_depth < _sc_issue_to:
                    _sc_depth = _sampled_chain_next_depth
                    _sc_offset = mtp_position_offset_for_cache(mtp_cache)
                    _sc_logits, _sc_hidden_next = rt.draft_mtp(
                        draft_hidden,
                        mx.array([[int(next_token)]]),
                        mtp_cache=mtp_cache,
                        return_hidden=True,
                        mtp_hidden_variant=mtp_hidden_variant,
                        mtp_depth=_sc_depth + 1,
                        position_offset=_sc_offset,
                    )
                    _sc_host_token, _sc_q = _qwen4_sampled_chain.serial_read(
                        _sc_plan, _sc_logits, _sc_uniforms[_sc_depth]
                    )
                    if _sc_q is None:
                        raise non_finite_logits_error(
                            np.zeros(1), "sampled draft chain (serial tail)"
                        )
                    _sc_source = int(next_token)
                    draft_tokens.append(_sc_host_token)
                    draft_probs.append(_sc_q)
                    draft_hidden = _sc_hidden_next[:, -1:, :]
                    draft_hidden_for_update.append(draft_hidden)
                    draft_hidden_update_keys.append(
                        (_sc_depth + 1, _sc_source)
                        if online_hidden_corrector_key == "token"
                        else _sc_depth + 1
                    )
                    drafted += 1
                    drafted_by_depth[_sc_depth] += 1
                    _sc_event = {
                        "depth": _sc_depth + 1,
                        "token": int(_sc_host_token),
                        "timing_s": {"draft": 0.0},
                        "mtp_corrector": None,
                        "draft_core": "sampled-chain-serial",
                    }
                    if _sc_offset is not None:
                        _sc_event["position_offset"] = int(_sc_offset)
                    event["drafts"].append(_sc_event)
                    next_token = _sc_host_token
                    _sampled_chain_next_depth = _sc_depth + 1
            _sc_elapsed = time.perf_counter() - _sc_started
            draft_time += _sc_elapsed
            if event["drafts"]:
                event["drafts"][-1]["timing_s"]["draft"] = _sc_elapsed
            if getattr(rt, "routed_moe_lane", False):
                from .kernels import launch_cuts
                launch_cuts.engaged("sampled_draft_chain", _sampled_chain_next_depth)
            _sampled_chain_rounds += 1
            if _sampled_chain_gate_table is not None and _sc_first_top is not None:
                _sampled_chain_gate_table.note_round(
                    _sc_first_top, len(draft_tokens), _sc_issue_to < cycle_depth
                )
            if _sc_issue_to < cycle_depth:
                # The gate stopped the chain: the round's depth is what it issued.
                event["gated_stop_depth"] = _sc_issue_to
                cycle_depth = _sc_issue_to
            _greedy_chain_used = _sampled_chain_next_depth >= cycle_depth
        if (
            _greedy_chain_eligible
            and not _greedy_chain_used
            and not used_device_core
            and cycle_depth > 0
            and _cc_draft_source_token is None
            and not _steer_active
            and mtp_cache is not None
        ):
            _chain_started = time.perf_counter()
            if (
                _qwen4_draft_prog_enabled
                and not _draft_conf_trace
                and not _vocab_guard_applied_full
            ):
                _dp_gkey = (int(cycle_depth), 0)
                _dp_gprog = _qwen4_draft_prog_cache.get(_dp_gkey)
                if _dp_gprog is None and _dp_gkey not in _qwen4_draft_prog_cache:
                    _dp_gprog = _qwen4_draft_program.for_request(
                        rt,
                        depth=int(cycle_depth),
                        draft_sampler=draft_sampler,
                    )
                    _qwen4_draft_prog_cache[_dp_gkey] = _dp_gprog
                if _dp_gprog is not None:
                    _dp_goffsets = [
                        mtp_position_offset_for_cache(mtp_cache, j)
                        for j in range(cycle_depth)
                    ]
                    _adv_gpending = _pending_mtp_advance
                    _adv_gtoks = None if _adv_gpending is None else _adv_gpending.tokens
                    _adv_gwin = (
                        _adv_gpending.full_window
                        if (_adv_gpending is not None and not live_output_detach_enabled)
                        else None
                    )
                    _adv_ghid = (
                        None
                        if (_adv_gpending is None or _adv_gwin is not None)
                        else _adv_gpending.hidden
                    )
                    _dp_gres = _dp_gprog.run_chain(
                        draft_hidden,
                        int(next_token),
                        mtp_cache,
                        committed=len(tokens),
                        rope_delta=fixed_m4_rope_delta,
                        advance_hidden=_adv_ghid,
                        advance_tokens=_adv_gtoks,
                        hidden_window=_adv_gwin,
                    )
                    if _dp_gres is not None:
                        _pending_mtp_advance = None
                        if mtp_cache is mtp_history_cache:
                            mtp_history_live_appended += _dp_gres.advanced_rows
                        _chain_elapsed = time.perf_counter() - _chain_started
                        draft_time += _chain_elapsed
                        _dp_glabel = (
                            "qwen4-draft-native"
                            if _dp_gres.native_used
                            else "qwen4-draft-compiled"
                        )
                        _dp_gsource = int(next_token)
                        for _dp_gi, (_dp_gtok, _dp_ghid) in enumerate(
                            zip(_dp_gres.tokens, _dp_gres.hiddens)
                        ):
                            draft_tokens.append(int(_dp_gtok))
                            draft_probs.append(None)
                            draft_hidden_for_update.append(_dp_ghid)
                            draft_hidden_update_keys.append(
                                (_dp_gi + 1, _dp_gsource)
                                if online_hidden_corrector_key == "token"
                                else _dp_gi + 1
                            )
                            drafted += 1
                            drafted_by_depth[_dp_gi] += 1
                            _dp_gev = {
                                "depth": _dp_gi + 1,
                                "token": int(_dp_gtok),
                                "timing_s": {
                                    "draft": _chain_elapsed
                                    if _dp_gi == len(_dp_gres.tokens) - 1
                                    else 0.0
                                },
                                "mtp_corrector": None,
                                "draft_core": _dp_glabel,
                            }
                            if _dp_goffsets[_dp_gi] is not None:
                                _dp_gev["position_offset"] = int(_dp_goffsets[_dp_gi])
                            event["drafts"].append(_dp_gev)
                            _dp_gsource = int(_dp_gtok)
                        draft_hidden = _dp_gres.hiddens[-1]
                        next_token = int(_dp_gres.tokens[-1])
                        _greedy_chain_used = True
        if (
            _greedy_chain_eligible
            and not _greedy_chain_used
            and not used_device_core
            and cycle_depth > 0
            and _cc_draft_source_token is None
            and not _steer_active
            and mtp_cache is not None
        ):
            if _pending_mtp_advance is not None and mtp_cache is mtp_history_cache:
                draft_time += flush_pending_mtp_advance(mtp_cache)
            _chain_started = time.perf_counter()
            _chain_tok = mx.array([[int(next_token)]])
            _chain_hidden = draft_hidden
            _chain_pending: list[mx.array] = []
            _chain_conf_pending: list[mx.array] = []
            _chain_offsets: list[int | None] = []
            # A long context's draft-head cache: each depth goes to the GPU on its
            # own, after the one before it finished, so its writes land in place
            # instead of copying the whole cache (qwen4_draft_device_chain.
            # writes_wait). Same arrays; otherwise one evaluation, as before.
            _chain_wait_in_place = _qwen4_sampled_chain.writes_wait(mtp_cache)
            _chain_prev: tuple[mx.array, ...] = ()
            for _chain_depth in range(cycle_depth):
                _chain_offset = mtp_position_offset_for_cache(mtp_cache)
                _chain_offsets.append(_chain_offset)
                _chain_logits, _chain_hidden_next = rt.draft_mtp(
                    _chain_hidden,
                    _chain_tok,
                    mtp_cache=mtp_cache,
                    return_hidden=True,
                    mtp_hidden_variant=mtp_hidden_variant,
                    mtp_depth=_chain_depth + 1,
                    position_offset=_chain_offset,
                )
                if _draft_k20_prescatter_plan is not None:
                    # MTPLX_QWEN4_DRAFT_K20_PRESCATTER on the greedy chain:
                    # the same argmax (and the same traced confidence) taken
                    # over the FR-Spec head's 65,536-row PRE-scatter output,
                    # with the winning local row mapped to its real token id
                    # by one device `mx.take` through the strictly ascending
                    # ranked table. Same token, same tie-break - the proof is
                    # in `qwen4_draft_k20_prescatter.greedy_chain_step`. Both
                    # arrays stay unevaluated, so this still costs the one
                    # `_eval` below and the 248,320-lane scatter behind
                    # `_chain_logits` is built and dropped, never run.
                    _chain_arg, _chain_conf = (
                        _qwen4_draft_k20_prescatter_greedy_step(
                            _draft_k20_prescatter_plan,
                            _chain_logits,
                            want_confidence=_draft_conf_trace,
                        )
                    )
                    _chain_pending.append(_chain_arg)
                    if _chain_conf is not None:
                        _chain_conf_pending.append(_chain_conf)
                else:
                    _chain_row = _chain_logits[:, -1, :][0]
                    _chain_arg = mx.argmax(_chain_row, axis=-1)
                    _chain_pending.append(_chain_arg)
                    if _draft_conf_trace:
                        # Greedy: max(row) IS the drafted token's logit, so
                        # this is p(drafted) without a gather. Lazy - rides
                        # the eval.
                        _chain_conf_pending.append(
                            mx.exp(mx.max(_chain_row) - mx.logsumexp(_chain_row))
                        )
                _chain_tok = _chain_arg.reshape(1, 1).astype(mx.int32)
                _chain_hidden = _chain_hidden_next[:, -1:, :]
                draft_hidden_for_update.append(_chain_hidden)
                if _chain_wait_in_place:
                    if _chain_prev:
                        _eval(*_chain_prev)
                        _qwen4_sampled_chain.note_wait()
                    _chain_prev = (_chain_arg, _chain_hidden)
                    mx.async_eval(*_chain_prev)
            _eval(*_chain_pending, *_chain_conf_pending, _chain_hidden)
            _chain_tokens = [int(a.item()) for a in _chain_pending]
            _chain_confs = [float(c.item()) for c in _chain_conf_pending]
            # Parallel-array invariant: draft_hidden_update_keys must track
            # draft_hidden_for_update position-for-position (the online-hidden
            # consumer indexes by position). Keys are host-cheap here — the
            # source token of depth d is next_token for d=0 and the previous
            # chained token after.
            for _chain_index in range(len(_chain_tokens)):
                _chain_feed_depth = _chain_index + 1
                _chain_source = (
                    int(next_token)
                    if _chain_index == 0
                    else _chain_tokens[_chain_index - 1]
                )
                draft_hidden_update_keys.append(
                    (_chain_feed_depth, _chain_source)
                    if online_hidden_corrector_key == "token"
                    else _chain_feed_depth
                )
            _chain_elapsed = time.perf_counter() - _chain_started
            draft_time += _chain_elapsed
            for _chain_index, _chain_token in enumerate(_chain_tokens):
                draft_tokens.append(_chain_token)
                draft_probs.append(None)
                if _draft_conf_trace:
                    draft_confidences.append(_chain_confs[_chain_index])
                drafted += 1
                drafted_by_depth[_chain_index] += 1
                _chain_event = {
                    "depth": _chain_index + 1,
                    "token": int(_chain_token),
                    "timing_s": {
                        "draft": _chain_elapsed
                        if _chain_index == len(_chain_tokens) - 1
                        else 0.0
                    },
                    "mtp_corrector": None,
                    "draft_core": "greedy-chain",
                }
                if _chain_offsets[_chain_index] is not None:
                    _chain_event["position_offset"] = int(_chain_offsets[_chain_index])
                event["drafts"].append(_chain_event)
            draft_hidden = _chain_hidden
            next_token = _chain_tokens[-1]
            _greedy_chain_used = True
        if (
            not used_device_core
            and not _greedy_chain_used
            and cycle_depth > 0
            and _pending_mtp_advance is not None
            and mtp_cache is mtp_history_cache
        ):
            draft_time += flush_pending_mtp_advance(mtp_cache)
        for depth_index in range(
            0 if (used_device_core or _greedy_chain_used) else cycle_depth
        ):
            source_token = int(next_token)
            step_mtp_cache = (
                mtp_cache if mtp_cache_policy == "persistent" else rt.make_mtp_cache()
            )
            draft_position_offset = mtp_position_offset_for_cache(step_mtp_cache)
            started = time.perf_counter()
            cache_depth = depth_index + 1
            ensemble_info: dict[str, Any] | None = None
            ensemble_base_logits = None
            ensemble_adapter_logits = None
            ensemble_base_hidden = None
            ensemble_adapter_hidden = None
            # The draft program's step (mtplx/draft_program.py), when it served.
            program_step = None
            ensemble_eligible = (
                adapter_ensemble_q
                and rt.mtp_adapter_path is not None
                and sampler.temperature > 0
                and draft_sampler.temperature <= 0
                and cache_depth >= adapter_ensemble_min_depth
                and cache_depth == cycle_depth
                and mtp_cache_policy == "persistent"
                and mtp_history_policy == "cycle"
                and step_mtp_cache is not None
            )
            if ensemble_eligible:
                cache_offset = _mtp_cache_offset(step_mtp_cache)
                base_result = rt.draft_mtp(
                    draft_hidden,
                    mx.array([[next_token]]),
                    mtp_cache=step_mtp_cache,
                    return_hidden=True,
                    mtp_hidden_variant=mtp_hidden_variant,
                    mtp_depth=0,
                    position_offset=draft_position_offset,
                )
                ensemble_base_logits, ensemble_base_hidden = base_result
                _eval(ensemble_base_logits, ensemble_base_hidden)
                _rollback_mtp_cache(step_mtp_cache, cache_offset)
                adapter_result = rt.draft_mtp(
                    draft_hidden,
                    mx.array([[next_token]]),
                    mtp_cache=step_mtp_cache,
                    return_hidden=True,
                    mtp_hidden_variant=mtp_hidden_variant,
                    mtp_depth=cache_depth,
                    position_offset=draft_position_offset,
                )
                ensemble_adapter_logits, ensemble_adapter_hidden = adapter_result
                draft_logits, draft_hidden_next = adapter_result
            else:
                if adapter_ensemble_q and cache_depth >= adapter_ensemble_min_depth:
                    adapter_ensemble_fallbacks += 1
                program_step = (
                    draft_program.step(
                        draft_hidden,
                        int(next_token),
                        step_mtp_cache,
                        depth=cache_depth,
                        committed=len(tokens),
                        rope_delta=_dense_draft_rope_delta(_dense_mrope_request),
                    )
                    if draft_program is not None
                    and step_mtp_cache is mtp_cache
                    and draft_position_offset is None
                    else None
                )
                if draft_program is not None and (
                    step_mtp_cache is not mtp_cache or draft_position_offset is not None
                ):
                    # Never on the admitted lane (persistent history, cache
                    # positions); counted should that change.
                    _draft_program.count_eager("explicit_position")
                if program_step is not None:
                    draft_logits, draft_hidden_next = program_step.logits, program_step.hidden
                else:
                    # A request the program admitted takes its eager steps the
                    # program's way (the capacity view, class B on the draft
                    # side); every other request keeps the stock step.
                    with _draft_program.capacity_view_scope(draft_program is not None):
                        draft_result = rt.draft_mtp(
                            draft_hidden,
                            mx.array([[next_token]]),
                            mtp_cache=step_mtp_cache,
                            return_hidden=True,
                            mtp_hidden_variant=mtp_hidden_variant,
                            mtp_depth=cache_depth,
                            position_offset=draft_position_offset,
                        )
                    draft_logits, draft_hidden_next = draft_result
            prepared_greedy_draft: tuple[int, SparseDistribution | None] | None = None
            # The depth choice's top values when they ride the draft's own
            # read (``_draft_confidence_top_values``); read after it.
            pending_policy_top_values: mx.array | None = None
            if combine_greedy_draft_read:
                draft_token, draft_q, draft_metrics = _greedy_draft_token_and_metrics(
                    draft_logits,
                    need_distribution=(
                        sampler.temperature > 0 and not target_prefix_verify
                    ),
                )
                greedy_confidence_sync_calls += 1
                prepared_greedy_draft = (draft_token, draft_q)
            elif draft_margin_threshold is not None:
                # The margin gate reads the metrics before the step's draw.
                draft_metrics = _draft_confidence_metrics(draft_logits[:, -1, :][0])
            else:
                draft_metrics = {}
                if wants_policy_metrics:
                    if program_step is not None and program_step.metrics is not None:
                        # The program read them with its step.
                        draft_metrics = dict(program_step.metrics)
                    else:
                        pending_policy_top_values = _draft_confidence_top_values(
                            draft_logits[:, -1, :][0]
                        )
            margin = draft_metrics.get("top2_margin")
            if (
                draft_margin_threshold is not None
                and margin is not None
                and margin < draft_margin_threshold
                and depth_index >= min_speculative_depth
            ):
                event["gated_stop_depth"] = depth_index + 1
                event["drafts"].append(
                    {
                        "depth": depth_index + 1,
                        "top2_margin": margin,
                        "speculation_skipped": True,
                    }
                )
                draft_time += time.perf_counter() - started
                break
            cache_key = _online_correction_cache_key(
                online_correction_cache_key,
                depth=cache_depth,
                primary=int(primary),
                source_token=source_token,
                draft_prefix=draft_tokens,
            )
            cache_enabled_for_depth = correction_cache_enabled and (
                (
                    online_correction_cache
                    and cache_depth >= online_correction_cache_min_depth
                )
                or (
                    prompt_correction_cache
                    and cache_depth >= prompt_correction_cache_min_depth
                )
            )
            reranker_info = None
            adaptive_width_stop = False
            cached_token = (
                correction_cache.get(cache_key) if cache_enabled_for_depth else None
            )
            if a3b_target_prefix_route is not None:
                device_draft_token = sample_token_ids_from_mlx_logits(
                    draft_logits[:, -1, :],
                    draft_sampler,
                    key=device_sample_key(rng, draft_sampler),
                )
                draft_token = None
                draft_q = None
            elif cached_token is not None:
                draft_token = int(cached_token)
                draft_q = (
                    SparseDistribution.one_hot(draft_token, int(draft_logits.shape[-1]))
                    if sampler.temperature > 0
                    else None
                )
                correction_cache_hits += 1
                if cache_key in prompt_seeded_cache_keys:
                    prompt_correction_cache_hits += 1
            elif (
                ensemble_eligible
                and ensemble_base_logits is not None
                and ensemble_adapter_logits is not None
            ):
                draft_token, draft_q, ensemble_info = _sample_adapter_ensemble_q(
                    ensemble_base_logits[:, -1, :][0],
                    ensemble_adapter_logits[:, -1, :][0],
                    epsilon=adapter_ensemble_epsilon,
                    rng=rng,
                )
                adapter_ensemble_calls += 1
                if bool(ensemble_info["changed"]):
                    adapter_ensemble_changed += 1
                selected = str(ensemble_info["selected"])
                if selected == "adapter":
                    adapter_ensemble_adapter_selected += 1
                    draft_hidden_next = ensemble_adapter_hidden
                    draft_logits = ensemble_adapter_logits
                elif selected == "base":
                    adapter_ensemble_base_selected += 1
                    draft_hidden_next = ensemble_base_hidden
                    draft_logits = ensemble_base_logits
                else:
                    adapter_ensemble_shared_selected += 1
                    draft_hidden_next = ensemble_adapter_hidden
                    draft_logits = ensemble_adapter_logits
            else:
                if (
                    mtp_topk_reranker is not None
                    and sampler.temperature > 0
                    and cache_depth in mtp_topk_reranker.depth_priors
                ):
                    reranked = mtp_topk_reranker.select(
                        draft_logits[:, -1, :][0],
                        depth=cache_depth,
                    )
                    if reranked is not None:
                        draft_token, reranker_info = reranked
                        draft_q = SparseDistribution.one_hot(
                            draft_token,
                            int(draft_logits.shape[-1]),
                        )
                        topk_reranker_calls += 1
                        if bool(reranker_info["changed"]):
                            topk_reranker_changed += 1
                        topk_reranker_selected_rank_sum += int(
                            reranker_info["selected_rank"]
                        )
                    else:
                        topk_reranker_fallbacks += 1
                        draft_token, draft_q = _sample_draft_from_logits(
                            draft_logits[:, -1, :][0],
                            draft_sampler,
                            rng,
                            need_distribution=(
                                sampler.temperature > 0 and not target_prefix_verify
                            ),
                        )
                else:
                    need_draft_distribution = (
                        sampler.temperature > 0 and not target_prefix_verify
                    )
                    if prepared_greedy_draft is not None:
                        draft_token, draft_q = prepared_greedy_draft
                        greedy_confidence_token_reuses += 1
                    elif program_step is not None and program_step.distribution is not None:
                        # The program's own support read of these logits: the
                        # distribution the separate read gives, the same draw.
                        draft_q = program_step.distribution
                        draft_token = sample_from_distribution(draft_q, rng)
                    elif _draft_k20_prescatter_plan is not None:
                        # MTPLX_QWEN4_DRAFT_K20_PRESCATTER: the same read the
                        # fixed-width reader does, on the FR-Spec head's
                        # compact row.  `draft_logits` is never evaluated on
                        # this branch, so the scatter behind it is never run.
                        draft_token, draft_q = _qwen4_draft_k20_prescatter_read(
                            _draft_k20_prescatter_plan,
                            draft_logits,
                            draft_sampler,
                            rng,
                            need_distribution=need_draft_distribution,
                        )
                    else:
                        draft_token, draft_q, adaptive_width_stop = cycle_draft_reader(
                            draft_logits,
                            depth_index=depth_index,
                            need_distribution=need_draft_distribution,
                            decision_margins=adaptive_width_decision_margins,
                        )
            if pending_policy_top_values is not None:
                draft_metrics = _confidence_metrics_from_top_values(pending_policy_top_values)
            elapsed_draft = time.perf_counter() - started
            draft_time += elapsed_draft
            if trace.enabled:
                trace_accounting_started = time.perf_counter()
                trace_draft_output_nbytes += _tree_nbytes(draft_logits) + _tree_nbytes(
                    draft_hidden_next
                )
                if (
                    ensemble_base_logits is not None
                    and ensemble_base_logits is not draft_logits
                ):
                    trace_draft_output_nbytes += _tree_nbytes(ensemble_base_logits)
                if (
                    ensemble_base_hidden is not None
                    and ensemble_base_hidden is not draft_hidden_next
                ):
                    trace_draft_output_nbytes += _tree_nbytes(ensemble_base_hidden)
                trace_accounting_time_s += (
                    time.perf_counter() - trace_accounting_started
                )
            if _draft_conf_needed:
                # One extra scalar sync per depth (default-off knobs).
                # Outside the draft_time window on purpose, self-timed into
                # trace accounting so its cost is visible, not hidden.
                conf_started = time.perf_counter()
                if draft_token is not None:
                    _conf_row = draft_logits[:, -1, :][0]
                    _conf_value_now = float(
                        mx.exp(
                            mx.max(_conf_row) - mx.logsumexp(_conf_row)
                        ).item()
                    )
                    draft_confidences.append(_conf_value_now)
                    if (
                        _draft_conf_width_threshold is not None
                        and _conf_value_now < _draft_conf_width_threshold
                    ):
                        # Keep this draft, skip deeper ones — rides the
                        # native gated-stop break below.
                        adaptive_width_stop = True
                        draft_confidence_width_stops += 1
                else:
                    draft_confidences.append(None)
                trace_accounting_time_s += time.perf_counter() - conf_started
            if _frspec_legacy_ids is not None:
                draft_token, draft_q = _restore_proposal_ids(
                    draft_token, draft_q, draft_logits.shape[-1], _frspec_legacy_ids, _frspec_legacy_full
                )

            draft_tokens.append(draft_token)
            draft_probs.append(draft_q)
            draft_cache_keys.append(cache_key)
            draft_hidden_base = draft_hidden_next[:, -1:, :]
            if mtp_corrector is not None:
                draft_hidden_base = mtp_corrector.apply_mlx(
                    draft_hidden_base,
                    depth=depth_index + 1,
                )
            feed_depth = depth_index + 1
            draft_hidden_for_update.append(draft_hidden_base)
            online_key: object = (
                (feed_depth, source_token)
                if online_hidden_corrector_key == "token"
                else feed_depth
            )
            draft_hidden_update_keys.append(online_key)
            draft_hidden = draft_hidden_base
            online_draft_event: dict[str, object] | None = None
            if (
                online_hidden_enabled
                and feed_depth <= online_hidden_max_feed_depth
                and feed_depth < cycle_depth
            ):
                started_online = time.perf_counter()
                update_count = online_hidden_update_counts.get(online_key, 0)
                delta = online_hidden_deltas.get(online_key)
                if delta is not None and update_count >= online_hidden_corrector_warmup:
                    draft_hidden = draft_hidden + (
                        float(online_hidden_corrector_alpha)
                        * delta.astype(draft_hidden.dtype)
                    )
                    online_hidden_apply_counts[online_key] = (
                        online_hidden_apply_counts.get(online_key, 0) + 1
                    )
                    online_draft_event = {
                        "feed_depth": feed_depth,
                        "key": online_hidden_corrector_key,
                        "source_token": source_token
                        if online_hidden_corrector_key == "token"
                        else None,
                        "applied": True,
                        "updates": update_count,
                        "apply_count": online_hidden_apply_counts[online_key],
                    }
                else:
                    online_draft_event = {
                        "feed_depth": feed_depth,
                        "key": online_hidden_corrector_key,
                        "source_token": source_token
                        if online_hidden_corrector_key == "token"
                        else None,
                        "applied": False,
                        "updates": update_count,
                    }
                online_hidden_corrector_time += time.perf_counter() - started_online
            next_token = draft_token
            drafted += 1
            drafted_by_depth[depth_index] += 1
            draft_event = {
                "depth": depth_index + 1,
                "token": draft_token,
                "timing_s": {"draft": elapsed_draft},
                "mtp_corrector": getattr(mtp_corrector, "kind", None)
                if mtp_corrector is not None
                else None,
                **draft_metrics,
            }
            if draft_position_offset is not None:
                draft_event["position_offset"] = int(draft_position_offset)
            if correction_cache_enabled:
                draft_event["online_correction_cache"] = {
                    "hit": cached_token is not None,
                    "enabled_for_depth": cache_enabled_for_depth,
                    "key_policy": online_correction_cache_key,
                    "key": list(cache_key),
                    "cached_token": int(cached_token)
                    if cached_token is not None
                    else None,
                    "prompt_seeded": cache_key in prompt_seeded_cache_keys,
                }
            if ensemble_info is not None:
                draft_event["adapter_ensemble_q"] = ensemble_info
            if reranker_info is not None:
                draft_event["mtp_topk_reranker"] = reranker_info
            if online_draft_event is not None:
                draft_event["online_hidden_corrector"] = online_draft_event
            event["drafts"].append(draft_event)
            if adaptive_width_stop:
                event["gated_stop_depth"] = depth_index + 1
                break
            if adaptive_policy is not None and hasattr(
                adaptive_policy, "should_continue_after_draft"
            ):
                policy_continue = adaptive_policy.should_continue_after_draft(
                    drafted_depth=depth_index + 1,
                    max_depth=cycle_depth,
                    draft_metrics=event["drafts"][-1],
                )
                event["drafts"][-1]["policy_continue"] = policy_continue
                if not bool(policy_continue.get("continue", True)):
                    event["gated_stop_depth"] = depth_index + 1
                    event["policy_stop"] = policy_continue
                    break

        record_adaptive_width_event(
            event,
            cycle_depth=cycle_depth,
            decision_margins=adaptive_width_decision_margins,
            selected_draft_depth=len(draft_tokens),
        )

        before_verify = None
        if a3b_target_prefix_route is None:
            # The family capture lane commits by replaying the GDN recurrences
            # from the pre-verify snapshot (commit_verified_window), so it needs
            # that snapshot regardless of MTPLX_SKIP_VERIFY_SNAPSHOT -- the same
            # rule the block round applies above. The lazy snapshot is
            # zero-copy, so honouring the skip here only removes the commit's
            # input and forces the rollback + re-forward fallback.
            if _skip_verify_snapshot() and not family_capture_commit_active:
                event["snapshot"] = "skipped_capture_commit_required"
            else:
                started = time.perf_counter()
                # The family capture lane only rebinds cache slots (never
                # setitem-mutates), so zero-copy lazy views are COW-safe and
                # skip the per-round eager clone of every GDN state.
                before_verify = (
                    snapshot_untrimmable_cache_lazy(cache)
                    if family_capture_commit_active
                    else snapshot_untrimmable_cache(cache)
                )
                elapsed_snapshot = time.perf_counter() - started
                snapshot_time += elapsed_snapshot
                _add_timing(event, "snapshot", elapsed_snapshot)
        lazy_bonus_verify_min_depth = _lazy_bonus_verify_min_depth()
        lazy_bonus_verify_requested = _lazy_bonus_verify_enabled()
        omit_speculative_bonus = _omit_bonus_enabled
        if a3b_target_prefix_route is not None and a3b_k2:
            # 3-row verify [primary, d1, d2]; greedy needs all 3 target rows so
            # the accept loop can commit a1/a2/a3 and pick the rebase point.
            lazy_bonus_verify = False
            bonus_distribution_row_needed = (
                not omit_speculative_bonus and len(tokens) + 1 < max_tokens
            )
            target_distribution_rows_needed = 3
            verified_token_count = 3
            verify_input_array = mx.array([[int(primary), *draft_tokens]])
        elif a3b_target_prefix_route is not None:
            lazy_bonus_verify = False
            bonus_distribution_row_needed = (
                not omit_speculative_bonus and len(tokens) + 1 < max_tokens
            )
            target_distribution_rows_needed = 1 + int(
                bonus_distribution_row_needed
            )
            verified_token_count = 2
            verify_input_array = mx.concatenate(
                (mx.array([[primary]]), device_draft_token.reshape(1, 1)),
                axis=1,
            )
        else:
            lazy_bonus_verify = (
                lazy_bonus_verify_requested
                and not lazy_target_distributions
                and not target_prefix_verify
                and len(draft_tokens) > 0
                and len(draft_tokens) >= lazy_bonus_verify_min_depth
                and not any(
                    _is_stop(token, stop_token_ids) for token in draft_tokens[:-1]
                )
            )
            bonus_distribution_row_needed = (
                not omit_speculative_bonus
                and not lazy_bonus_verify
                and len(draft_tokens) > 0
                and len(tokens) + len(draft_tokens) < max_tokens
                and not any(_is_stop(token, stop_token_ids) for token in draft_tokens)
            )
            target_distribution_rows_needed = len(draft_tokens) + (
                1 if bonus_distribution_row_needed else 0
            )
            verify_input = [primary] + (
                draft_tokens[:-1] if lazy_bonus_verify else draft_tokens
            )
            verified_token_count = len(verify_input)
            verify_input_array = mx.array([verify_input])
        event["verify_width"] = int(verified_token_count)
        if lazy_bonus_verify:
            lazy_bonus_verify_calls += 1
        event["lazy_bonus_verify"] = {
            "enabled": bool(lazy_bonus_verify),
            "requested": bool(lazy_bonus_verify_requested),
            "disabled_by": "lazy_target_distributions"
            if lazy_bonus_verify_requested
            and lazy_target_distributions
            and not target_prefix_verify
            else None,
            "min_depth": int(lazy_bonus_verify_min_depth),
            "verify_input_tokens": int(verified_token_count),
            "draft_tokens": int(len(draft_tokens)),
        }
        event["speculative_bonus"] = {
            "omitted": bool(omit_speculative_bonus),
            "distribution_row_needed": bool(bonus_distribution_row_needed),
        }
        if qsa_mtp_precompute_active:
            started_indexer_stage = time.perf_counter()
            target_indexer_plans = precompute_and_stage_qsa_replay_caches(
                cache,
                # Lazy-bonus verification appends the omitted final draft
                # through one follow-up target forward on the all-accepted
                # path. Reserve both writes now so that follow-up remains in
                # the same bucket.
                window_tokens=verified_token_count + int(lazy_bonus_verify),
            )
            if target_indexer_plans:
                _add_timing(
                    event,
                    "target_indexer_precompute",
                    time.perf_counter() - started_indexer_stage,
                )
        set_native_mlp_context(len(tokens))
        started_forward = time.perf_counter()
        captures = None
        family_capture_scope = (
            rt.model.verify_capture_scope()
            if family_capture_commit_active
            else contextlib.nullcontext()
        )
        with (
            # The verify phase and, for an image request, its positions:
            # decode-time trunk forwards rope at sequence_index + mrope delta
            # (equal axes past the prompt table). Every other trunk forward
            # of this loop enters the same scope.
            _decode_trunk_scope(vision_splice),
            model_forward_kind("target_verify"),
            # Greedy exactness contract: at t<=0 the verify forward must match
            # M=1 AR numerics (row-stable affine QMV + precise attention gate).
            # Sampled requests keep the fast vk/nax kernels.
            exact_verify(sampler.temperature <= 0),
            row_stable_verify(sampler.temperature <= 0),
            family_capture_scope,
        ):
            if verify_strategy in {"capture_commit", "graphbank_capture_commit"}:
                if compiled_verify_bank is not None:
                    verify_logits, verify_hidden, captures = (
                        compiled_verify_bank.forward_ar_capture(
                            verify_input_array,
                            cache=cache,
                            return_hidden=True,
                            hidden_variant=base_hidden_variant,
                            committed_count=len(tokens) - 1,
                        )
                    )
                    event["verify_route"] = (
                        compiled_verify_bank.last_dispatch_route("compiled_bank")
                    )
                elif graphbank is not None:
                    event["verify_route"] = "graphbank"
                    verify_logits, verify_hidden, captures = (
                        graphbank.forward_ar_capture(
                            verify_input_array,
                            cache=cache,
                            return_hidden=True,
                            hidden_variant=base_hidden_variant,
                        )
                    )
                else:
                    event["verify_route"] = "eager_capture"
                    capture_forward = capture_forward_routes[len(draft_tokens) - 1]
                    verify_logits, verify_hidden, captures = capture_forward(
                        verify_input_array,
                        cache=cache,
                        return_hidden=True,
                        hidden_variant=base_hidden_variant,
                        capture_backend=verify_core_backend,
                    )
            elif a3b_target_prefix_route is not None and a3b_k2:
                # k=2 3-row verify.  Returns the two mid-window rebase states
                # (post-row-0, post-row-1); the accept loop picks which one the
                # next cycle rebases from after a d1 or d2 reject.
                if a3b_rebase_state is not None:
                    event["verify_route"] = "a3b_m3_rebased"
                    (
                        verify_logits,
                        verify_hidden,
                        a3b_m3_rebase0_state,
                        a3b_m3_rebase1_state,
                    ) = a3b_target_prefix_route.verify_m3_rebased(
                        verify_input_array, a3b_rebase_state
                    )
                    a3b_rebase_state = None
                else:
                    event["verify_route"] = "a3b_m3"
                    (
                        verify_logits,
                        verify_hidden,
                        a3b_m3_rebase0_state,
                        a3b_m3_rebase1_state,
                    ) = a3b_target_prefix_route.verify_m3(verify_input_array)
                # a3b_primary_state (the K1 single-rebase leaf) is unused on the
                # k=2 path: the reject rebase selects m3 rebase0/rebase1 instead.
            elif a3b_target_prefix_route is not None:
                if a3b_rebase_state is not None:
                    # Deferred-correction fold: the pending correction is
                    # this cycle's primary and the verify runs from the
                    # stashed post-primary state of the cycle that rejected
                    # it -- the repair_m1 forward never happens.
                    event["verify_route"] = "a3b_m2_rebased"
                    verify_logits, verify_hidden, a3b_primary_state = (
                        a3b_target_prefix_route.verify_m2_rebased(
                            verify_input_array, a3b_rebase_state
                        )
                    )
                    a3b_rebase_state = None
                else:
                    event["verify_route"] = "a3b_m2"
                    verify_logits, verify_hidden, a3b_primary_state = (
                        a3b_target_prefix_route.verify_m2(verify_input_array)
                    )
            elif (
                qwen4_fixed_m4_compiled_verify
                and compiled_verify_bank is not None
                and verified_token_count == 4
            ):
                verify_logits, verify_hidden, captures = (
                    compiled_verify_bank.forward_fixed_m4(
                        verify_input_array,
                        host_input_ids=verify_input,
                        completion_tokens=tokens,
                        committed_count=len(tokens) - 1,
                        cache=cache,
                        return_hidden=True,
                        hidden_variant=base_hidden_variant,
                    )
                )
                event["verify_route"] = (
                    compiled_verify_bank.last_dispatch_route("compiled_bank_m4")
                )
            elif compiled_verify_bank is not None:
                # A round of the fixed-M4 lane that verifies two or three rows
                # (its drafts stopped early, or the draft depth is below 3)
                # replays the lane's step at its width; None when the bank
                # keeps that round on its eager forward, with the reason
                # counted (``fixed_m4_narrow``).
                _narrow_round = (
                    compiled_verify_bank.replay_fixed_m4_narrow(
                        verify_input_array,
                        host_input_ids=verify_input,
                        completion_tokens=tokens,
                        committed_count=len(tokens) - 1,
                        cache=cache,
                        hidden_variant=base_hidden_variant,
                    )
                    if qwen4_fixed_m4_compiled_verify and 1 < verified_token_count < 4
                    else None
                )
                if _narrow_round is not None:
                    verify_logits, verify_hidden = _narrow_round
                    event["verify_route"] = (
                        compiled_verify_bank.last_dispatch_route("compiled_bank_m4")
                    )
                else:
                    # Replace only the target forward. target_prefix keeps its
                    # authoritative snapshot/trim, pre-sampling, and correction
                    # forward; captures here must not change its commit semantics.
                    verify_logits, verify_hidden, _compiled_captures = (
                        compiled_verify_bank.forward_ar_capture(
                            verify_input_array,
                            cache=cache,
                            return_hidden=True,
                            hidden_variant=base_hidden_variant,
                            committed_count=len(tokens) - 1,
                        )
                    )
                    event["verify_route"] = (
                        compiled_verify_bank.last_dispatch_route("compiled_bank_tp")
                    )
            elif graphbank is not None:
                event["verify_route"] = "graphbank_plain"
                verify_logits, verify_hidden = graphbank.forward_ar(
                    verify_input_array,
                    cache=cache,
                    return_hidden=True,
                    hidden_variant=base_hidden_variant,
                )
            else:
                event["verify_route"] = "eager_plain"
                verify_logits, verify_hidden = rt.forward_ar(
                    verify_input_array,
                    cache=cache,
                    return_hidden=True,
                    hidden_variant=base_hidden_variant,
                )
        elapsed_verify_forward = time.perf_counter() - started_forward
        verify_forward_time += elapsed_verify_forward
        _add_timing(event, "verify_forward", elapsed_verify_forward)
        # The rows the window is verified and sampled against. Under a grammar
        # constraint each is masked at its own grammar position (as the AR lane
        # masks each step), so acceptance, residual corrections and the
        # pre-computed bonus distributions draw from the masked target law at
        # every drafted position. The mask lives only in this copy:
        # verify_logits stays the model's raw output, because its rows become
        # the row kept for the next cycle, the repair rows and the final state
        # the session bank stores, and one request's grammar must never reach
        # another request that restores that state.
        accept_logits = verify_logits
        _mtp_g_native = False
        if constraint is not None:
            started_window_mask = time.perf_counter()
            accept_logits, _mtp_g_receipt = _v3_coordinator.apply_constraint_window_masks(
                constraint,
                verify_logits,
                draft_tokens[: max(0, int(verified_token_count) - 1)],
                slot_id=0,
                rope_delta=int(_dense_rope_delta or 0),
                offset=len(prompt_ids) + len(tokens) - 1,
                has_image_history=vision_splice is not None,
                prefer_native_cb=_v3_native_grammar_cb,
            )
            _mtp_g_native = bool(_mtp_g_receipt.get("gpu_grammar_masked", False))
            _v3_grammar_route_counts[str(_mtp_g_receipt.get("route", "unknown"))] += 1
            _add_timing(
                event,
                "constraint_window_mask",
                time.perf_counter() - started_window_mask,
            )
        target_distribution_batch = None
        target_distributions = None
        target_prefix_tokens: list[int] | None = None
        target_distribution_precomputed = False
        elapsed_target_distribution_eval = 0.0
        started_eval = time.perf_counter()
        if target_prefix_verify:
            target_distribution_rows = min(
                int(verify_logits.shape[1]),
                target_distribution_rows_needed,
            )
            target_distribution_logits = accept_logits[:, :target_distribution_rows, :]
            started_distribution = time.perf_counter()
            if _steer_active:
                # Steering on the target_prefix lane (Loop Guard + Thinking
                # Guard): the accepted token is always the pre-sampled target
                # id, so overlays must land on the pre-sample logits. Row r
                # conditions on the committed tokens plus the in-block draft
                # prefix before position r.
                _guarded_rows = []
                for _row_index in range(int(target_distribution_rows)):
                    _row = target_distribution_logits[:, _row_index, :].reshape(-1)
                    _row_overlay = _steer_overlay(
                        [*tokens, *draft_tokens[:_row_index]]
                    )
                    if _row_overlay:
                        _row = apply_penalties_mlx(
                            _row, None, penalty_overlay=_row_overlay
                        )
                    _guarded_rows.append(_row)
                target_distribution_logits = mx.stack(_guarded_rows, axis=0)[
                    None, ...
                ]
            # Every token this lane commits is one of these samples (a kept
            # draft equals it, a correction and the bonus are it), so they
            # take their key from the request's seeded generator, as the
            # other lanes' host draws do: the seed then fixes the answer in
            # any process (MLX seeds its own generator from the clock).
            sampled_target_ids = sample_token_ids_from_mlx_logits(
                target_distribution_logits,
                sampler,
                key=device_sample_key(rng, sampler),
            )
            if a3b_target_prefix_route is not None and not a3b_k2:
                _eval(sampled_target_ids, device_draft_token)
                draft_token = int(np.asarray(device_draft_token).reshape(-1)[0])
                draft_tokens[0] = draft_token
                event["drafts"][0]["token"] = draft_token
            else:
                # k=2 (and non-compiled) already hold host-int draft tokens.
                _eval(sampled_target_ids)
            target_prefix_tokens = [
                int(token) for token in np.asarray(sampled_target_ids).reshape(-1)
            ]
            elapsed_target_distribution_eval = (
                time.perf_counter() - started_distribution
            )
            target_distribution_materialized_rows += int(target_distribution_rows)
            target_distribution_materialized_windows += 1
            verify_target_distribution_time += elapsed_target_distribution_eval
            target_distribution_precomputed = True
            event["target_distribution_materialized"] = {
                "mode": "target_prefix",
                "exact": True,
                "p_q_residual": False,
                "rows": int(target_distribution_rows),
                "time_s": float(elapsed_target_distribution_eval),
                "top_k": int(sampler.top_k),
            }
            if defer_verify_hidden_eval:
                verify_eval_timings = {
                    "verify_logits_eval_time_s": elapsed_target_distribution_eval,
                    "verify_hidden_eval_time_s": 0.0,
                    "verify_joint_eval_time_s": 0.0,
                }
                event["defer_verify_hidden_eval"] = {
                    "mode": "target_prefix",
                    "verify_hidden_mode": verify_hidden_mode,
                    "rows": int(target_distribution_rows),
                    "time_s": float(elapsed_target_distribution_eval),
                }
            elif captures is not None:
                verify_eval_timings = _eval_verify_outputs(
                    accept_logits, verify_hidden, captures
                )
            else:
                verify_eval_timings = _eval_verify_outputs(accept_logits, verify_hidden)
        elif (
            defer_verify_hidden_eval
            and sampler.temperature > 0
            and not lazy_target_distributions
            and not _steer_active
            and (
                batch_target_arrays or _batch_target_distributions_enabled()
            )
        ):
            target_distribution_rows = min(
                int(verify_logits.shape[1]),
                target_distribution_rows_needed,
            )
            target_distribution_logits = accept_logits[:, :target_distribution_rows, :]
            started_distribution = time.perf_counter()
            if batch_target_arrays:
                target_distribution_batch = _batched_target_distributions(
                    compiled_verify_bank,
                    verify_logits,
                    accept_logits,
                    target_distribution_logits,
                    target_distribution_rows,
                    sampler,
                )
            else:
                target_distributions = _distributions_from_mlx_logits(
                    target_distribution_logits,
                    sampler,
                )
            elapsed_target_distribution_eval = (
                time.perf_counter() - started_distribution
            )
            target_distribution_materialized_rows += int(target_distribution_rows)
            target_distribution_materialized_windows += 1
            verify_eval_timings = {
                "verify_logits_eval_time_s": elapsed_target_distribution_eval,
                "verify_hidden_eval_time_s": 0.0,
                "verify_joint_eval_time_s": 0.0,
            }
            verify_target_distribution_time += elapsed_target_distribution_eval
            target_distribution_precomputed = True
            event["defer_verify_hidden_eval"] = {
                "mode": "target_distribution_first",
                "verify_hidden_mode": verify_hidden_mode,
                "batch_target_arrays": bool(batch_target_arrays),
                "batch_target_distributions": bool(
                    _batch_target_distributions_enabled()
                ),
                "rows": int(target_distribution_rows),
                "time_s": float(elapsed_target_distribution_eval),
            }
        elif captures is not None:
            verify_eval_timings = _eval_verify_outputs(
                accept_logits, verify_hidden, captures
            )
        else:
            verify_eval_timings = _eval_verify_outputs(accept_logits, verify_hidden)
        elapsed_verify_eval = time.perf_counter() - started_eval
        eval_attributed = sum(float(value) for value in verify_eval_timings.values())
        elapsed_verify_eval_unattributed = max(
            0.0, elapsed_verify_eval - eval_attributed
        )
        verify_logits_eval_time += float(
            verify_eval_timings["verify_logits_eval_time_s"]
        )
        verify_hidden_eval_time += float(
            verify_eval_timings["verify_hidden_eval_time_s"]
        )
        verify_joint_eval_time += float(verify_eval_timings["verify_joint_eval_time_s"])
        verify_eval_unattributed_time += elapsed_verify_eval_unattributed
        verify_eval_time += elapsed_verify_eval
        _add_timing(event, "verify_eval", elapsed_verify_eval)
        _add_timing(
            event,
            "verify_eval_logits",
            float(verify_eval_timings["verify_logits_eval_time_s"]),
        )
        _add_timing(
            event,
            "verify_eval_hidden",
            float(verify_eval_timings["verify_hidden_eval_time_s"]),
        )
        _add_timing(
            event,
            "verify_eval_joint",
            float(verify_eval_timings["verify_joint_eval_time_s"]),
        )
        _add_timing(
            event, "verify_target_distribution", elapsed_target_distribution_eval
        )
        _add_timing(event, "verify_eval_unattributed", elapsed_verify_eval_unattributed)
        elapsed_verify = elapsed_verify_forward + elapsed_verify_eval
        verify_time += elapsed_verify
        target_time += elapsed_verify
        verify_calls += 1
        _mtp_verify_route = str(event.get("verify_route", "eager_plain"))
        _mtp_used_bank = (
            compiled_verify_bank is not None
            and not _mtp_verify_route.startswith(("eager", "graphbank", "a3b_"))
        )
        _record_bank_round_coverage(
            route=_mtp_verify_route,
            used_bank=_mtp_used_bank,
            proposal_source="mtp",
            grammar_masked_native=_mtp_g_native,
        )
        if trace.enabled:
            trace_accounting_started = time.perf_counter()
            trace_verify_output_nbytes += (
                _tree_nbytes(verify_logits)
                + _tree_nbytes(verify_hidden)
                + _tree_nbytes(captures)
            )
            trace_accounting_time_s += time.perf_counter() - trace_accounting_started
        if graphbank is not None:
            event["graphbank"] = graphbank.to_dict()

        accepted_count = 0
        rejection_correction: int | None = None
        started_accept = time.perf_counter()
        if (
            sampler.temperature > 0
            and not target_distribution_precomputed
            and not lazy_target_distributions
            and not _steer_active
        ):
            target_distribution_rows = min(
                int(verify_logits.shape[1]),
                target_distribution_rows_needed,
            )
            target_distribution_logits = accept_logits[:, :target_distribution_rows, :]
            if batch_target_arrays:
                target_distribution_batch = _batched_target_distributions(
                    compiled_verify_bank,
                    verify_logits,
                    accept_logits,
                    target_distribution_logits,
                    target_distribution_rows,
                    sampler,
                )
            elif _batch_target_distributions_enabled():
                target_distributions = _distributions_from_mlx_logits(
                    target_distribution_logits,
                    sampler,
                )
            if target_distribution_batch is not None or target_distributions is not None:
                target_distribution_materialized_rows += int(target_distribution_rows)
                target_distribution_materialized_windows += 1
                event["target_distribution_materialized"] = {
                    "mode": "accept_path",
                    "rows": int(target_distribution_rows),
                    "batch_target_arrays": bool(batch_target_arrays),
                    "batch_target_distributions": bool(
                        _batch_target_distributions_enabled()
                    ),
                }
        lazy_target_distribution_rows = 0
        lazy_target_distribution_time = 0.0
        lazy_target_distribution_window_counted = False
        if _penalties_active:
            # Force the lazy per-row verify path: the batched/prefix precomputes
            # build one un-penalized distribution per block and cannot carry the
            # per-row counts.
            target_prefix_tokens = None
            target_distribution_batch = None
        elif _steer_active:
            # Steering active (Loop Guard armed and/or Thinking Guard forcing):
            # null only the batch so p/q rows rebuild per position with the
            # merged overlay. target_prefix_tokens stays — the target_prefix
            # pre-sample above already carried the overlay (and its lane has
            # no draft distributions to fall back on).
            target_distribution_batch = None
        # MTPLX_QWEN4_BLOCK_VERIFY (default off): build the window's block
        # ladder BEFORE the accept loop. It is a deterministic function of the
        # rows and the drafted tokens -- it consults no uniform and draws
        # nothing -- and the M4 verify has already produced every target row,
        # so the whole ladder is available up front and the loop only reads it.
        # `build_verifier` returns None (keep the shipped law for this window)
        # unless all D draft rows and all D target rows are already on the
        # host, so arming the flag never forces the lazy path to materialise a
        # row it meant to skip. Greedy and target-prefix windows have no
        # distributions at all and are excluded here.
        _host_accept_drafts = draft_tokens
        _bv = None
        if (
            _QWEN4_BLOCK_VERIFY
            and _host_accept_drafts
            and sampler.temperature > 0
            and target_prefix_tokens is None
        ):
            _bv = _qwen4_build_block_verifier(
                draft_tokens=draft_tokens,
                draft_probs=draft_probs,
                target_batch=target_distribution_batch,
                target_list=(
                    target_distributions
                    if target_distributions is not None
                    and not _penalties_active
                    and not _steer_active
                    else None
                ),
            )
        # Grammar clamp (#186 phase 3): drafts are proposed unmasked, so the
        # committed window must stop at the grammar's legal prefix. The masked
        # verify rows already give an illegal draft zero target probability;
        # the clamp is the backstop. One stateless validate call per cycle;
        # the matcher itself only advances through committed tokens at the
        # top-of-cycle sync.
        constraint_legal_prefix = (
            constraint.validate_prefix(list(draft_tokens))
            if constraint is not None
            else None
        )
        # Batched greedy accept (#315c1 port, default OFF pending our ABBA):
        # at temp<=0 the per-depth accept reduction is R serial
        # argmax(row).item() host syncs; one 2-D argmax over the draft rows
        # collapses them to a single sync. Guard mirrors the stock branch's
        # own preconditions exactly: penalties and steering fall through to
        # the per-row path (they mutate the row before the argmax), and a
        # grammar constraint needs no guard: accept_logits rows are already
        # masked, for this argmax and the stock one alike. _row_guard_overlay is
        # provably None here: it is assigned from _steer_overlay only when
        # _steer_active, which this guard excludes. Exactness rests on MLX
        # argmax tie-break identity between the 1-D and 2-D dispatches —
        # gated by test_batched_greedy_argmax_tiebreak_identity before this
        # knob may default on. Bonus row NOT ported (stale-row hazard via
        # maybe_rebase_decode_state on the all-accept path).
        _batched_target_tokens: list[int] | None = None
        if (
            _trio_context_ok
            and sampler.temperature <= 0
            and not _penalties_active
            and not _steer_active
            and len(draft_tokens) > 0
            and int(verify_logits.shape[1]) >= len(draft_tokens)
            and _batched_greedy_accept_enabled
        ):
            _batched_target_tokens = mx.argmax(
                accept_logits[0, : len(draft_tokens), :], axis=-1
            ).tolist()
        _v3_mtp_bonus: int | None = None
        if (
            (_resolved_compute_mode == _V3ComputeMode.SMODE_EXTREME or _v3_verifier_env_enabled)
            and target_prefix_tokens is None
            and not _penalties_active
            and not _steer_active
            and len(_host_accept_drafts) > 0
            and int(accept_logits.shape[1]) >= len(_host_accept_drafts) + 1
        ):
            _v3_mtp_drafts = [int(t) for t in _host_accept_drafts]
            _v3_mtp_tree = _V3SpeculativeTree.from_chain(
                int(primary),
                _v3_mtp_drafts,
                proposal_source=_V3ProposalSource.MTP_CHAIN,
                draft_distributions=(
                    draft_probs[: len(_v3_mtp_drafts)] if sampler.temperature > 0 else None
                ),
                is_copy=False,
                selected_before_draw=True,
                temperature=float(sampler.temperature),
                top_p=float(sampler.top_p),
                top_k=int(sampler.top_k),
            )
            _v3_mtp_base_off = len(prompt_ids) + len(tokens) - 1
            _v3_mtp_slot = _V3RoundSlotInput(
                slot_id=0,
                generation=step + 1,
                width=len(_v3_mtp_drafts) + 1,
                kept_count=len(_v3_mtp_drafts) + 1,
                offset=_v3_mtp_base_off,
                committed_base_offset=_v3_mtp_base_off,
                rope_delta=int(_dense_rope_delta or 0),
                max_output_tokens=int(max_tokens),
                emitted_tokens=len(tokens),
                sampled=bool(sampler.temperature > 0),
                has_grammar=constraint is not None,
                has_image_history=vision_splice is not None,
                rng=_V3RngCounter(seed=int(seed), position=len(tokens), draw=0),
            )
            _v3_mtp_res = _v3_verifier.verify_tree(
                _v3_mtp_tree,
                accept_logits[0],
                _v3_mtp_slot,
                sampler,
                stop_token_ids=frozenset(int(t) for t in stop_token_ids),
                omit_bonus=_omit_bonus_enabled,
            )
            _record_v3_verify_telemetry(_v3_mtp_res, source_name="mtp_chain")
            _v3_nacc = len(_v3_mtp_res.accepted_tokens)
            if constraint_legal_prefix is not None and _v3_nacc > constraint_legal_prefix:
                _v3_nacc = int(constraint_legal_prefix)
            _v3_probs = list(_v3_mtp_res.accept_probabilities)
            for _v3_di, _v3_dt in enumerate(_v3_mtp_drafts):
                _v3_acc_now = _v3_di < _v3_nacc
                _v3_ap = float(_v3_probs[_v3_di]) if _v3_di < len(_v3_probs) else (1.0 if _v3_acc_now else 0.0)
                if _v3_di < len(event["drafts"]):
                    event["drafts"][_v3_di]["accepted"] = _v3_acc_now
                    event["drafts"][_v3_di]["accept_probability"] = _v3_ap
                accept_probability_sum_by_depth[_v3_di] += _v3_ap
                if _v3_acc_now:
                    accepted += 1
                    accepted_count += 1
                    accepted_by_depth[_v3_di] += 1
                    if _is_stop(int(_v3_dt), stop_token_ids):
                        break
                else:
                    rejected += 1
                    event["rejected_at_depth"] = _v3_di + 1
                    _v3_raw_corr = (
                        _v3_mtp_res.commit.bonus_token_id
                        if _v3_mtp_res.commit.bonus_token_id is not None
                        else _v3_mtp_res.commit.pending_input_token_id
                    )
                    _v3_corr = -1 if _v3_raw_corr is None else int(_v3_raw_corr)
                    if _v3_di < len(event["drafts"]) and _v3_corr >= 0:
                        event["drafts"][_v3_di]["correction"] = _v3_corr
                    if sampler.temperature > 0 and _v3_corr >= 0 and (
                        constraint is None
                        or constraint.validate_prefix([*_v3_mtp_drafts[:_v3_di], _v3_corr])
                        == _v3_di + 1
                    ):
                        rejection_correction = _v3_corr
                    break
            if (
                _v3_nacc == len(_v3_mtp_drafts)
                and _v3_mtp_res.commit.bonus_token_id is not None
                and (
                    constraint is None
                    or constraint.validate_prefix(
                        [*_v3_mtp_drafts, int(_v3_mtp_res.commit.bonus_token_id)]
                    )
                    == len(_v3_mtp_drafts) + 1
                )
            ):
                _v3_mtp_bonus = int(_v3_mtp_res.commit.bonus_token_id)
            if _v3_mtp_res.relaxed_receipt is not None and _v3_mtp_res.relaxed_receipt.policy_active:
                event["v3_relaxed_receipt"] = {
                    "measured_kl_nats": float(_v3_mtp_res.relaxed_receipt.measured_kl_nats),
                    "mean_tv_distance": float(_v3_mtp_res.relaxed_receipt.mean_tv_distance),
                    "relaxed_accepts": int(_v3_mtp_res.relaxed_receipt.relaxed_accepts),
                    "exact_accepts": int(_v3_mtp_res.relaxed_receipt.exact_accepts),
                    "kl_budget_clamps": int(_v3_mtp_res.relaxed_receipt.kl_budget_clamps),
                }
            _host_accept_drafts = []
        for depth_index, draft_token in enumerate(_host_accept_drafts):
            target_logits_for_draft = accept_logits[:, depth_index, :]
            if _steer_active:
                _row_guard_overlay = _steer_overlay(
                    [*tokens, *draft_tokens[:depth_index]]
                )
            else:
                _row_guard_overlay = None
            if _penalties_active:
                # Exact per-position prefix counts: committed completion
                # (incl. this step's primary, already in `tokens`) + the in-block
                # draft tokens *before* this position. Rebuilt per position so it
                # cannot drift; an incremental counter is a perf follow-up.
                _working_counts: Counter[int] = Counter(tokens)
                _working_counts.update(draft_tokens[:depth_index])
            target_p_for_cache = None
            if sampler.temperature <= 0:
                if _batched_target_tokens is not None:
                    target_token = int(_batched_target_tokens[depth_index])
                else:
                    _greedy_row = target_logits_for_draft[0]
                    if _penalties_active or _row_guard_overlay:
                        _greedy_row = apply_penalties_mlx(
                            _greedy_row,
                            _working_counts if _penalties_active else None,
                            sampler.presence_penalty,
                            sampler.frequency_penalty,
                            penalty_overlay=_row_guard_overlay,
                        )
                    target_token = int(mx.argmax(_greedy_row, axis=-1).item())
                accepted_now = draft_token == target_token
                accept_prob = 1.0 if accepted_now else 0.0
                correction = target_token
            elif target_prefix_tokens is not None:
                target_token = int(target_prefix_tokens[depth_index])
                accepted_now = int(draft_token) == target_token
                accept_prob = 1.0 if accepted_now else 0.0
                correction = target_token
            elif target_distribution_batch is not None:
                draft_q = draft_probs[depth_index]
                if draft_q is None:
                    raise RuntimeError("non-greedy MTP requires draft distributions")
                p = target_distribution_batch.probability(depth_index, draft_token)
                q = (
                    draft_q.probability(draft_token)
                    if isinstance(draft_q, SparseDistribution)
                    else float(draft_q[draft_token])
                )
                accept_prob = (
                    1.0 if q <= 0 and p > 0 else (0.0 if q <= 0 else min(1.0, p / q))
                )
                if _bv is not None:
                    # Block verification: the CONDITIONAL accept probability
                    # a_d = w_d / w_{d-1}, precomputed from the same rows.
                    # Reduces to min(1, p/q) whenever the ladder is still at 1.
                    accept_prob = _bv.accept_probability[depth_index]
                accepted_now = float(rng.random()) <= accept_prob
                target_p_for_cache = (
                    target_distribution_batch.to_distribution(depth_index)
                    if online_correction_cache
                    and depth_index + 1 >= online_correction_cache_min_depth
                    else None
                )
                if accepted_now:
                    correction = draft_token
                elif _bv is not None:
                    # The block law's SCALED residual (c_{d-1}*p - q)+, one
                    # rng.choice exactly as the shipped residual takes.
                    correction = sample_from_distribution(
                        _bv.scaled_residual(depth_index), rng
                    )
                else:
                    correction = sample_from_distribution(
                        residual_distribution(
                            target_p_for_cache
                            if target_p_for_cache is not None
                            else target_distribution_batch.to_distribution(depth_index),
                            draft_q,
                        ),
                        rng,
                    )
            else:
                target_p = (
                    target_distributions[depth_index]
                    if target_distributions is not None
                    and not _penalties_active
                    and not _steer_active
                    else None
                )
                if target_p is None:
                    started_target_distribution = time.perf_counter()
                    target_p = _distribution_from_mlx_logits(
                        target_logits_for_draft[0],
                        sampler,
                        token_counts=_working_counts if _penalties_active else None,
                        penalty_overlay=_row_guard_overlay,
                    )
                    elapsed_target_distribution = (
                        time.perf_counter() - started_target_distribution
                    )
                    lazy_target_distribution_time += elapsed_target_distribution
                    lazy_target_distribution_rows += 1
                    if not lazy_target_distribution_window_counted:
                        target_distribution_materialized_windows += 1
                        lazy_target_distribution_window_counted = True
                    target_distribution_materialized_rows += 1
                    verify_target_distribution_time += elapsed_target_distribution
                    verify_logits_eval_time += elapsed_target_distribution
                    verify_eval_time += elapsed_target_distribution
                    verify_time += elapsed_target_distribution
                    target_time += elapsed_target_distribution
                draft_q = draft_probs[depth_index]
                if draft_q is None:
                    raise RuntimeError("non-greedy MTP requires draft distributions")
                accept_prob = compute_acceptance_probability(
                    target_p, draft_q, draft_token
                )
                if _bv is not None:
                    # Block verification: see the batched branch above. `_bv`
                    # is only ever built when every target row was already
                    # materialised, so it is None on the lazy path that just
                    # built `target_p` here.
                    accept_prob = _bv.accept_probability[depth_index]
                accepted_now = float(rng.random()) <= accept_prob
                target_p_for_cache = target_p
                if accepted_now:
                    correction = draft_token
                elif _bv is not None:
                    correction = sample_from_distribution(
                        _bv.scaled_residual(depth_index), rng
                    )
                else:
                    correction = sample_from_distribution(
                        residual_distribution(target_p, draft_q), rng
                    )
                if not accepted_now and _env_truthy("MTPLX_DELTA_TELEMETRY"):
                    # Tree Stage-0 pricing (2026-08-25): would a sibling branch
                    # have caught this rejection? Record the rank of the
                    # committed correction inside the DRAFT's own candidate
                    # list — Δ_r = P(correction == draft rank-2/3) is the
                    # entire economic case for a B2/B3 fork at depth r.
                    try:
                        _dt_rank = -1
                        if isinstance(draft_q, SparseDistribution):
                            _dt_order = np.argsort(-draft_q.probs)
                            _dt_ids = draft_q.token_ids[_dt_order][:4]
                            _dt_hits = np.nonzero(
                                _dt_ids == int(correction))[0]
                            if _dt_hits.size:
                                _dt_rank = int(_dt_hits[0])
                        print(
                            f"[delta-telemetry] depth={depth_index + 1} "
                            f"correction_rank={_dt_rank}",
                            file=sys.stderr, flush=True,
                        )
                    except Exception:  # noqa: BLE001 — telemetry never breaks decode
                        pass

            if (
                constraint_legal_prefix is not None
                and accepted_now
                and depth_index >= constraint_legal_prefix
            ):
                # Backstop: the grammar forbids this draft here. Its masked
                # verify row gives it zero probability, so acceptance cannot
                # reach this line except through a zero uniform draw; reject
                # it and let the next cycle's masked primary resample the
                # position from the constrained distribution.
                accepted_now = False
                accept_prob = 0.0
                event["drafts"][depth_index]["constraint_clamped"] = True

            event["drafts"][depth_index]["accepted"] = accepted_now
            event["drafts"][depth_index]["accept_probability"] = float(accept_prob)
            event["drafts"][depth_index]["correction"] = int(correction)
            # Under MTPLX_QWEN4_BLOCK_VERIFY this sum (and the per-draft
            # `accept_probability` above) carries a_d = w_d / w_{d-1}, the
            # CONDITIONAL probability that depth's coin accepts given the
            # window reached it -- the same operational meaning min(1, p/q)
            # has, and it still equals min(1, p/q) whenever the reach ladder
            # is at 1. What it stops being is an estimator of the TV overlap
            # beta_d: E[alpha] = beta is a property of min(1, rho) and does
            # not survive the water-fill.
            accept_probability_sum_by_depth[depth_index] += float(accept_prob)
            if _draft_conf_trace:
                # After the constraint clamp: attribute to the COMMITTED
                # outcome. Bounds guard covers lanes with no draft logits
                # (device cores, cc) whose confidence list stayed empty.
                _conf_value = (
                    draft_confidences[depth_index]
                    if depth_index < len(draft_confidences)
                    else None
                )
                if _conf_value is not None:
                    draft_confidence_sum_by_depth[depth_index] += _conf_value
                    draft_confidence_count_by_depth[depth_index] += 1
                    _conf_bucket = depth_index * 10 + min(9, int(_conf_value * 10))
                    if accepted_now:
                        draft_confidence_accepted_sum_by_depth[
                            depth_index
                        ] += _conf_value
                        draft_confidence_accepted_count_by_depth[depth_index] += 1
                        draft_confidence_accepted_hist_flat[_conf_bucket] += 1
                    else:
                        draft_confidence_rejected_sum_by_depth[
                            depth_index
                        ] += _conf_value
                        draft_confidence_rejected_count_by_depth[depth_index] += 1
                        draft_confidence_rejected_hist_flat[_conf_bucket] += 1

            if accepted_now:
                accepted += 1
                accepted_count += 1
                accepted_by_depth[depth_index] += 1
                if _is_stop(draft_token, stop_token_ids):
                    break
                continue

            rejected += 1
            event["rejected_at_depth"] = depth_index + 1
            if (
                online_correction_cache
                and target_prefix_tokens is None
                and depth_index + 1 >= online_correction_cache_min_depth
                and depth_index < len(draft_cache_keys)
            ):
                cached_target = int(
                    correction
                    if sampler.temperature <= 0
                    else _distribution_argmax(
                        target_p_for_cache
                        if target_p_for_cache is not None
                        else target_distribution_batch.to_distribution(depth_index)
                    )
                )
                correction_cache[draft_cache_keys[depth_index]] = cached_target
                prompt_seeded_cache_keys.discard(draft_cache_keys[depth_index])
                correction_cache_stores += 1
                event["drafts"][depth_index]["online_correction_cache"][
                    "stored_token"
                ] = cached_target
            if (
                sampler.temperature > 0
                or a3b_target_prefix_route is not None
            ) and (
                constraint is None
                or constraint.validate_prefix(
                    [*draft_tokens[:depth_index], int(correction)]
                )
                == depth_index + 1
            ):
                # A residual drawn from a masked row is grammar-legal; the
                # legality check is the backstop (an illegal one is dropped,
                # not committed, and the masked primary resamples the
                # position). Greedy normally defers the correction to the next cycle's
                # argmax over the retained rejection row, but the compiled
                # K1 route's fixed cycle geometry commits + repair-forwards
                # the correction in-cycle, so it must be recorded at any
                # temperature -- under greedy `correction` IS the
                # pre-sampled argmax target id (the AR token).
                rejection_correction = int(correction)
            break
        elapsed_accept = max(
            0.0,
            time.perf_counter() - started_accept - lazy_target_distribution_time,
        )
        accept_time += elapsed_accept
        _add_timing(event, "accept", elapsed_accept)
        if _draft_shortlist_state is not None:
            # The ids the verify step just ranked join the shortlist for the
            # rounds after this one; the round is counted under the head that
            # drafted it.
            if target_distribution_batch is not None:
                _draft_shortlist_state.note_targets(target_distribution_batch.token_ids)
            _draft_shortlist_state.note_round(len(draft_tokens), accepted_count)
        if lazy_target_distribution_rows:
            event["target_distribution_materialized"] = {
                "mode": "lazy_accept_path",
                "rows": int(lazy_target_distribution_rows),
                "time_s": float(lazy_target_distribution_time),
                "batch_target_arrays": False,
                "batch_target_distributions": False,
            }
            _add_timing(
                event,
                "verify_target_distribution_lazy_accept",
                lazy_target_distribution_time,
            )

        event["accepted_depths"] = accepted_count
        if _sampled_chain_gate_table is not None:
            _sampled_chain_gate_table.note_accepted(accepted_count)
        if _forkev is not None:
            # Fork-EV shadow round observation (see mtplx/forkev_telemetry.py
            # for the full accounting contract). Runs once per verify round
            # after the accept outcome is final (post grammar clamp); reads
            # only host-side arrays. Failures count, never raise or reroute.
            try:
                _fk_rejected = event.get("rejected_at_depth")
                _fk_index = int(_fk_rejected) - 1 if _fk_rejected else None
                _fk_drafts = event.get("drafts") or []
                _forkev.observe_round(
                    draft_probs=draft_probs,
                    attempted=len(draft_tokens),
                    accepted=accepted_count,
                    rejection_index=_fk_index,
                    correction=int(correction) if _fk_index is not None else None,
                    clamped=bool(
                        _fk_index is not None
                        and _fk_index < len(_fk_drafts)
                        and _fk_drafts[_fk_index].get("constraint_clamped")
                    ),
                )
            except Exception:  # noqa: BLE001 — telemetry never breaks decode
                _forkev.errors += 1
        if adaptive_policy is not None:
            _policy_now = time.perf_counter()
            _policy_kwargs: dict[str, float | int] = {}
            if (
                getattr(adaptive_policy, "accepts_verify_cost", False)
                and (
                    compiled_verify_bank is None
                    or compiled_verify_bank.stats["traces"] == _policy_traces_before
                )
            ):
                # Compilation is paid once per shape; it remains in wall time
                # but must not masquerade as the recurring cost of this depth.
                _policy_kwargs.update(
                    verify_time_s=verify_time - _policy_verify_before,
                    draft_time_s=draft_time - _policy_draft_before,
                )
            if getattr(adaptive_policy, "accepts_cycle_ms", False):
                _policy_kwargs["cycle_ms"] = (
                    _policy_now - _policy_cycle_started
                ) * 1000.0
            if getattr(adaptive_policy, "accepts_kv_len", False):
                _policy_kwargs["kv_len"] = len(prompt_ids) + len(tokens)
            _policy_cycle_started = _policy_now
            event["policy"] = adaptive_policy.observe(
                attempted_depth=max(1, len(draft_tokens)),
                accepted_depths=accepted_count,
                **_policy_kwargs,
            )

        if _dtemp_controller is not None and _cc_draft_source_token is None:
            # Observe only rounds whose pos-1 draft was SAMPLED from the
            # draft sampler (the copy-streak substitution proposes the prompt
            # continuation as a point mass — not a dtemp observation; copy-
            # BLOCK rounds `continue` before drafting and never reach here).
            # The observable is the pos-1 accept probability min(1, p/q) —
            # same expectation as the receipt ladders' pos-1 rate, far lower
            # variance than the accept coin. On a transition, rebinding the
            # loop-local draft_sampler is sufficient: the cycle draft readers
            # close over this variable and shape q from the SAME config they
            # sample with, so acceptance stays exact by construction.
            _dtemp_drafts = event.get("drafts")
            if _dtemp_drafts:
                _dtemp_pos1 = _dtemp_drafts[0].get("accept_probability")
                if _dtemp_pos1 is not None:
                    _dtemp_new = _dtemp_controller.observe_round(
                        float(_dtemp_pos1)
                    )
                    if _dtemp_new is not None:
                        draft_sampler = replace(
                            draft_sampler, temperature=float(_dtemp_new)
                        )
                        event["adaptive_dtemp_transition"] = {
                            "temperature": float(_dtemp_new),
                            "state": _dtemp_controller.state,
                            "ema": round(float(_dtemp_controller.ema), 4),
                            "observed_rounds": int(
                                _dtemp_controller.observed_rounds
                            ),
                        }

        if online_hidden_enabled and draft_hidden_for_update:
            started_online = time.perf_counter()
            update_events = []
            for feed_depth, predicted_hidden in enumerate(
                draft_hidden_for_update, start=1
            ):
                if feed_depth > online_hidden_max_feed_depth:
                    continue
                if feed_depth > int(verify_hidden.shape[1]):
                    continue
                if accepted_count < feed_depth - 1:
                    continue
                online_key = draft_hidden_update_keys[feed_depth - 1]
                target_hidden = verify_hidden[:, feed_depth - 1 : feed_depth, :].astype(
                    mx.float32
                )
                residual = target_hidden - predicted_hidden.astype(mx.float32)
                previous = online_hidden_deltas.get(online_key)
                if previous is None:
                    updated = residual
                else:
                    updated = (
                        float(online_hidden_corrector_decay) * previous
                        + (1.0 - float(online_hidden_corrector_decay)) * residual
                    )
                _eval(updated)
                online_hidden_deltas[online_key] = updated
                online_hidden_update_counts[online_key] = (
                    online_hidden_update_counts.get(online_key, 0) + 1
                )
                update_events.append(
                    {
                        "feed_depth": feed_depth,
                        "key": online_hidden_corrector_key,
                        "source_token": (
                            online_key[1]
                            if online_hidden_corrector_key == "token"
                            and isinstance(online_key, tuple)
                            else None
                        ),
                        "updates": online_hidden_update_counts[online_key],
                        "accepted_prefix_required": feed_depth - 1,
                    }
                )
            elapsed_online = time.perf_counter() - started_online
            online_hidden_corrector_time += elapsed_online
            if update_events:
                event["online_hidden_corrector_updates"] = update_events
                _add_timing(event, "online_hidden_corrector_update", elapsed_online)

        if accepted_count == len(draft_tokens):
            committed = [primary] + draft_tokens
            tokens.extend(draft_tokens)
            if (
                compiled_verify_bank is not None
                and compiled_verify_bank.can_defer_gdn_commit()
            ):
                compiled_verify_bank.defer_gdn_commit(cache, verified_token_count)
                if lazy_bonus_verify:
                    compiled_verify_bank.flush_deferred_gdn(cache)
            if _mtp_history_uses_committed_cache(mtp_history_policy):
                assert mtp_cache is not None and cycle_mtp_offset is not None
                if qsa_mtp_precompute_active:
                    if (
                        _qwen4_draft_prog_enabled
                        and _qwen4_mtp_adv_prog is not None
                        and not lazy_bonus_verify
                        and mtp_position_offset_for_cache(mtp_cache) is None
                        and not trace.enabled
                    ):
                        _rec_t0 = time.perf_counter()
                        _, _pending_mtp_advance = _qwen4_mtp_advance.plan_and_rewind_reconcile(
                            mtp_cache,
                            cycle_offset=cycle_mtp_offset,
                            committed_tokens=committed,
                            primary_hidden=hidden,
                            authoritative_after_primary=verify_hidden[
                                :, : max(0, len(committed) - 1), :
                            ],
                            next_hidden_contiguous_source=verify_hidden,
                        )
                        draft_time += time.perf_counter() - _rec_t0
                    else:
                        draft_time += reconcile_mtp_indexer_history(
                            mtp_cache,
                            cycle_offset=cycle_mtp_offset,
                            committed_tokens=committed,
                            primary_hidden=hidden,
                            authoritative_after_primary=verify_hidden[
                                :, : max(0, len(committed) - 1), :
                            ],
                        )
                else:
                    if (
                        _qwen4_draft_prog_enabled
                        and _qwen4_mtp_adv_prog is not None
                        and not lazy_bonus_verify
                        and mtp_position_offset_for_cache(mtp_cache) is None
                        and not trace.enabled
                    ):
                        _rec_t0 = time.perf_counter()
                        _, _pending_mtp_advance = _qwen4_mtp_advance.plan_and_rewind_reconcile(
                            mtp_cache,
                            cycle_offset=cycle_mtp_offset,
                            committed_tokens=committed,
                            primary_hidden=hidden,
                            authoritative_after_primary=verify_hidden[
                                :, : max(0, len(committed) - 1), :
                            ],
                            next_hidden_contiguous_source=verify_hidden,
                        )
                        draft_time += time.perf_counter() - _rec_t0
                    else:
                        _rollback_mtp_cache(mtp_cache, cycle_mtp_offset + 1)
                        draft_time += append_mtp_history(
                            mtp_cache,
                            verify_hidden[:, : max(0, len(committed) - 1), :],
                            committed[1:],
                        )
            if lazy_bonus_verify:
                started_bonus_commit_forward = time.perf_counter()
                with (
                    _decode_trunk_scope(vision_splice),
                    row_stable_verify(sampler.temperature <= 0),
                ):
                    bonus_commit_logits, bonus_commit_hidden = rt.forward_ar(
                        mx.array([[int(draft_tokens[-1])]]),
                        cache=cache,
                        return_hidden=True,
                        hidden_variant=base_hidden_variant,
                    )
                elapsed_bonus_commit_forward = (
                    time.perf_counter() - started_bonus_commit_forward
                )
                started_bonus_commit_eval = time.perf_counter()
                _eval(bonus_commit_logits, bonus_commit_hidden)
                elapsed_bonus_commit_eval = (
                    time.perf_counter() - started_bonus_commit_eval
                )
                elapsed_bonus_commit = (
                    elapsed_bonus_commit_forward + elapsed_bonus_commit_eval
                )
                lazy_bonus_commit_time += elapsed_bonus_commit
                verify_forward_time += elapsed_bonus_commit_forward
                verify_eval_time += elapsed_bonus_commit_eval
                verify_joint_eval_time += elapsed_bonus_commit_eval
                verify_time += elapsed_bonus_commit
                target_time += elapsed_bonus_commit
                commit_time += elapsed_bonus_commit
                event["lazy_bonus_verify"]["bonus_commit_forward_s"] = float(
                    elapsed_bonus_commit_forward
                )
                event["lazy_bonus_verify"]["bonus_commit_eval_s"] = float(
                    elapsed_bonus_commit_eval
                )
                _add_timing(
                    event,
                    "lazy_bonus_commit_forward",
                    elapsed_bonus_commit_forward,
                )
                _add_timing(
                    event,
                    "lazy_bonus_commit_eval",
                    elapsed_bonus_commit_eval,
                )
                logits, hidden = own_live_logits_hidden(
                    bonus_commit_logits[:, -1, :],
                    bonus_commit_hidden[:, -1:, :],
                )
            else:
                logits, hidden = own_live_logits_hidden(
                    verify_logits[:, len(draft_tokens), :],
                    verify_hidden[:, -1:, :],
                )
            if any(_is_stop(token, stop_token_ids) for token in draft_tokens):
                stop_origin = "accepted_draft"
                tokens = _truncate_after_first_stop(tokens, stop_token_ids)
                detach_capture_committed_state(len(tokens))
                maybe_detach_dirty_state(len(tokens))
                maybe_eval_state_roots(event, len(tokens))
                emit_new_tokens()
                emit_round(event)
                break
            detach_capture_committed_state(len(tokens))
            maybe_detach_dirty_state(len(tokens))
            maybe_rebase_decode_state(len(tokens))
            emit_new_tokens()
            if len(tokens) < max_tokens:
                if omit_speculative_bonus:
                    event["bonus_token_omitted"] = True
                    maybe_eval_state_roots(event, len(tokens))
                    emit_round(event)
                    emit_trace()
                    continue
                started_bonus = time.perf_counter()
                bonus_target_distribution_time = 0.0
                if _v3_mtp_bonus is not None and not lazy_bonus_verify:
                    bonus = int(_v3_mtp_bonus)
                elif (
                    target_prefix_tokens is not None
                    and len(target_prefix_tokens) > len(draft_tokens)
                ):
                    bonus = int(target_prefix_tokens[len(draft_tokens)])
                elif target_distribution_batch is not None and not lazy_bonus_verify:
                    bonus = target_distribution_batch.sample(len(draft_tokens), rng)
                elif (
                    target_distributions is not None
                    and not lazy_bonus_verify
                    and not _penalties_active
                    and not _steer_active
                    and len(target_distributions) > len(draft_tokens)
                ):
                    bonus = sample_from_distribution(
                        target_distributions[len(draft_tokens)],
                        rng,
                    )
                else:
                    started_bonus_distribution = time.perf_counter()
                    bonus_row = logits[0]
                    if constraint is not None:
                        # The bonus follows every accepted draft. It is masked
                        # here, at the draw, and never in `logits`: that row is
                        # kept for the next cycle and the banked final state,
                        # and a state rebase above may have just replaced it.
                        bonus_row = constraint.mask_logits_row(
                            bonus_row, prefix=draft_tokens
                        )
                    # all-accept bonus: tokens already includes the committed block,
                    # so Counter(tokens) is the correct prefix for this next token.
                    bonus, _ = _sample_from_logits(
                        bonus_row,
                        sampler,
                        rng,
                        token_counts=Counter(tokens) if _penalties_active else None,
                        penalty_overlay=(
                            _steer_overlay(tokens)
                            if _steer_active
                            else None
                        ),
                    )
                    if sampler.temperature > 0:
                        bonus_target_distribution_time = (
                            time.perf_counter() - started_bonus_distribution
                        )
                        if not lazy_target_distribution_window_counted:
                            target_distribution_materialized_windows += 1
                            lazy_target_distribution_window_counted = True
                        target_distribution_materialized_rows += 1
                        verify_target_distribution_time += bonus_target_distribution_time
                        verify_logits_eval_time += bonus_target_distribution_time
                        verify_eval_time += bonus_target_distribution_time
                        verify_time += bonus_target_distribution_time
                        target_time += bonus_target_distribution_time
                        materialized = event.get("target_distribution_materialized")
                        if isinstance(materialized, dict) and str(
                            materialized.get("mode", "")
                        ).startswith("lazy"):
                            materialized["mode"] = "lazy_accept_bonus_path"
                            materialized["rows"] = int(materialized.get("rows") or 0) + 1
                            materialized["time_s"] = float(
                                materialized.get("time_s") or 0.0
                            ) + float(bonus_target_distribution_time)
                        else:
                            event["target_distribution_materialized"] = {
                                "mode": "lazy_bonus_path",
                                "rows": 1,
                                "time_s": float(bonus_target_distribution_time),
                                "batch_target_arrays": False,
                                "batch_target_distributions": False,
                            }
                        _add_timing(
                            event,
                            "verify_target_distribution_lazy_bonus",
                            bonus_target_distribution_time,
                        )
                elapsed_bonus = max(
                    0.0,
                    time.perf_counter() - started_bonus - bonus_target_distribution_time,
                )
                bonus_time += elapsed_bonus
                _add_timing(event, "bonus_sample", elapsed_bonus)
                if constraint is not None and (
                    constraint.validate_prefix([*draft_tokens, int(bonus)])
                    != len(draft_tokens) + 1
                ):
                    # Backstop (the bonus row is masked, so its sample is
                    # legal): skip an illegal bonus (same control path as
                    # omit_speculative_bonus). `logits` already holds the
                    # bonus-position row, so the next cycle's masked primary
                    # resamples this exact position from the constrained
                    # distribution.
                    event["bonus_token_constraint_skipped"] = True
                    maybe_eval_state_roots(event, len(tokens))
                    emit_round(event)
                    emit_trace()
                    continue
                tokens.append(bonus)
                pending_primary = bonus
                bonus_tokens += 1
                event["bonus_token"] = int(bonus)
                emit_new_tokens()
                if _is_stop(bonus, stop_token_ids):
                    stop_origin = "bonus"
                    maybe_eval_state_roots(event, len(tokens))
                    emit_round(event)
                    emit_trace()
                    break
            maybe_eval_state_roots(event, len(tokens))
            emit_round(event)
            emit_trace()
            continue

        committed = [primary] + draft_tokens[:accepted_count]
        if a3b_target_prefix_route is not None:
            committed.append(rejection_correction)
            correction_tokens += 1
            tokens.extend(committed[1:])
            # Deferred-correction fold: no repair_m1 forward.  The correction
            # is emitted as the pending primary; the next verify runs the M2
            # graph FROM the stashed post-primary state and computes the
            # correction's row itself.  Byte-neutral vs repair: M2 row-0
            # arithmetic is install-enforced bit-identical to the fused M1
            # route.  Drafting for the folded cycle consumes the rejection
            # boundary row (the primary's verify row), the same hidden the
            # committed-history append pairs with the correction.
            pending_primary = int(rejection_correction)
            if a3b_k2:
                # Rebase to the state matching the accepted prefix: 0 accepted
                # -> post-row-0, 1 accepted -> post-row-1, 2 accepted -> the
                # live post-row-2 state already written by verify_m3 (no
                # rebase).  The next verify_m3 starts from here.
                if accepted_count >= 2:
                    a3b_rebase_state = None
                elif accepted_count == 1:
                    a3b_rebase_state = a3b_m3_rebase1_state
                else:
                    a3b_rebase_state = a3b_m3_rebase0_state
            else:
                a3b_rebase_state = a3b_primary_state
            deferred_correction_repairs += 1
            event["capture_repair"] = "route_pending_correction"
            event["pending_primary"] = int(rejection_correction)
            if _mtp_history_uses_committed_cache(mtp_history_policy):
                if qsa_mtp_precompute_active:
                    if (
                        _qwen4_draft_prog_enabled
                        and _qwen4_mtp_adv_prog is not None
                        and mtp_position_offset_for_cache(mtp_cache) is None
                        and not trace.enabled
                    ):
                        _rec_t0 = time.perf_counter()
                        _, _pending_mtp_advance = _qwen4_mtp_advance.plan_and_rewind_reconcile(
                            mtp_cache,
                            cycle_offset=cycle_mtp_offset,
                            committed_tokens=[primary, rejection_correction],
                            primary_hidden=hidden,
                            authoritative_after_primary=verify_hidden[:, 0:1, :],
                            next_hidden_contiguous_source=verify_hidden,
                        )
                        draft_time += time.perf_counter() - _rec_t0
                    else:
                        draft_time += reconcile_mtp_indexer_history(
                            mtp_cache,
                            cycle_offset=cycle_mtp_offset,
                            committed_tokens=[primary, rejection_correction],
                            primary_hidden=hidden,
                            authoritative_after_primary=verify_hidden[:, 0:1, :],
                        )
                else:
                    if (
                        _qwen4_draft_prog_enabled
                        and _qwen4_mtp_adv_prog is not None
                        and mtp_position_offset_for_cache(mtp_cache) is None
                        and not trace.enabled
                    ):
                        _rec_t0 = time.perf_counter()
                        _, _pending_mtp_advance = _qwen4_mtp_advance.plan_and_rewind_reconcile(
                            mtp_cache,
                            cycle_offset=cycle_mtp_offset,
                            committed_tokens=[primary, rejection_correction],
                            primary_hidden=hidden,
                            authoritative_after_primary=verify_hidden[:, 0:1, :],
                            next_hidden_contiguous_source=verify_hidden,
                        )
                        draft_time += time.perf_counter() - _rec_t0
                    else:
                        _rollback_mtp_cache(mtp_cache, cycle_mtp_offset + 1)
                        draft_time += append_mtp_history(
                            mtp_cache,
                            verify_hidden[:, 0:1, :],
                            [rejection_correction],
                        )
            cache_committed_token_count = max(0, len(tokens) - 1)
            maybe_detach_dirty_state(cache_committed_token_count)
            logits, hidden = own_live_logits_hidden(
                verify_logits[:, 0:1, :].reshape(1, -1),
                verify_hidden[:, 0:1, :],
            )
            maybe_rebase_decode_state(cache_committed_token_count)
            maybe_eval_state_roots(event, cache_committed_token_count)
            emit_round(event)

            if any(_is_stop(token, stop_token_ids) for token in committed):
                stop_origin = _stop_origin_for_committed(
                    committed, stop_token_ids, has_correction=True
                )
                stop_index = next(
                    i
                    for i, token in enumerate(tokens)
                    if _is_stop(token, stop_token_ids)
                )
                tokens = tokens[: stop_index + 1]
                emit_new_tokens()
                emit_trace()
                break
            emit_new_tokens()
            emit_trace()
            continue

        if rejection_correction is not None:
            committed.append(rejection_correction)
            correction_tokens += 1
        tokens.extend(committed[1:])

        committed_prefix_len = 1 + accepted_count
        committed_from_capture = False
        committed_from_trim = False
        cache_committed_token_count = len(tokens)
        if rejection_correction is not None:
            cache_committed_token_count = max(0, cache_committed_token_count - 1)
        capture_commit_detach_components = capture_commit_detach_due(
            cache_committed_token_count
        )
        if (
            verify_strategy in {"capture_commit", "graphbank_capture_commit"}
            and captures is not None
        ):
            from .gdn_capture import commit_captured_prefix

            started_commit = time.perf_counter()
            commit_detach_stats = {"arrays": 0, "bytes": 0}
            committed_from_capture = commit_captured_prefix(
                cache,
                captures,
                keep_tokens=committed_prefix_len,
                verified_tokens=verified_token_count,
                detach_components=capture_commit_detach_components,
                detach_mode=capture_commit_detach_mode,
                detach_stats=commit_detach_stats,
            )
            elapsed_commit = time.perf_counter() - started_commit
            capture_commit_time += elapsed_commit
            if int(commit_detach_stats.get("arrays", 0)) > 0:
                capture_commit_detach_events += 1
                capture_commit_detach_time_s += elapsed_commit
                capture_commit_detach_arrays += int(commit_detach_stats["arrays"])
                capture_commit_detach_bytes += int(commit_detach_stats["bytes"])
            _add_timing(event, "capture_commit", elapsed_commit)

        if (
            not committed_from_capture
            and family_capture_commit_active
            and before_verify is not None
        ):
            started_commit = time.perf_counter()
            defer_gdn_now = (
                compiled_verify_bank is not None
                and compiled_verify_bank.can_defer_gdn_commit()
            )
            if defer_gdn_now:
                committed_from_capture = rt.model.commit_verified_window(
                    cache,
                    before_verify.states,
                    keep_tokens=committed_prefix_len,
                    verified_tokens=verified_token_count,
                    committed_tokens=len(tokens),
                    defer_gdn=True,
                )
                if committed_from_capture:
                    if not compiled_verify_bank.defer_gdn_commit(
                        cache, committed_prefix_len
                    ):
                        committed_from_capture = rt.model.commit_verified_window(
                            cache,
                            before_verify.states,
                            keep_tokens=committed_prefix_len,
                            verified_tokens=verified_token_count,
                            committed_tokens=len(tokens),
                        )
            else:
                committed_from_capture = rt.model.commit_verified_window(
                    cache,
                    before_verify.states,
                    keep_tokens=committed_prefix_len,
                    verified_tokens=verified_token_count,
                    committed_tokens=len(tokens),
                )
            elapsed_commit = time.perf_counter() - started_commit
            if committed_from_capture:
                capture_commit_time += elapsed_commit
                _add_timing(event, "family_capture_commit", elapsed_commit)

        if committed_from_capture and compiled_verify_bank is not None:
            # The native executor's next verify call wants this commit
            # evaluated before it can replay (graphbank
            # ``dispatch_committed_state``; nothing happens unless the last
            # verify call was native and the switch is on).
            started_commit = time.perf_counter()
            if compiled_verify_bank.dispatch_committed_state():
                elapsed_commit = time.perf_counter() - started_commit
                capture_commit_time += elapsed_commit
                _add_timing(event, "capture_commit_dispatch", elapsed_commit)

        if (
            not committed_from_capture
            and verify_strategy in {"trim_commit", "target_prefix"}
            and before_verify is not None
        ):
            started_trim_commit = time.perf_counter()
            committed_from_trim = trim_verified_window_to_prefix(
                cache,
                before_verify,
                verified_tokens=verified_token_count,
                keep_tokens=committed_prefix_len,
            )
            elapsed_trim_commit = time.perf_counter() - started_trim_commit
            if committed_from_trim:
                commit_time += elapsed_trim_commit
                _add_timing(event, "trim_commit", elapsed_trim_commit)
        if (
            not committed_from_capture
            and not committed_from_trim
            and before_verify is None
        ):
            # The verify snapshot was skipped (MTPLX_SKIP_VERIFY_SNAPSHOT=1,
            # the product-profile default) and no capture/trim lane committed.
            # All-trimmable caches can still repair exactly by trimming the
            # uncommitted verify tail — without this, the first rejection on
            # such a lane raised and killed the request.
            started_trim_commit = time.perf_counter()
            committed_from_trim = trim_verified_window_without_snapshot(
                cache,
                verified_tokens=len(verify_input),
                keep_tokens=committed_prefix_len,
            )
            elapsed_trim_commit = time.perf_counter() - started_trim_commit
            if committed_from_trim:
                commit_time += elapsed_trim_commit
                _add_timing(event, "trim_commit", elapsed_trim_commit)
            else:
                _add_timing(event, "trim_commit_failed", elapsed_trim_commit)

        if committed_from_capture:
            event["capture_repair"] = "captured_prefix_commit"
            if rejection_correction is None:
                repair_logits, repair_hidden = own_live_logits_hidden(
                    verify_logits[
                        :, committed_prefix_len - 1 : committed_prefix_len, :
                    ],
                    verify_hidden[
                        :, committed_prefix_len - 1 : committed_prefix_len, :
                    ],
                )
            else:
                repair_logits, repair_hidden = own_live_logits_hidden(
                    verify_logits[
                        :, committed_prefix_len - 1 : committed_prefix_len, :
                    ],
                    verify_hidden[
                        :, committed_prefix_len - 1 : committed_prefix_len, :
                    ],
                )
                pending_primary = int(rejection_correction)
                deferred_correction_repairs += 1
                event["capture_repair"] = "captured_prefix_pending_correction"
                event["pending_primary"] = int(rejection_correction)
        elif committed_from_trim:
            if rejection_correction is None:
                repair_logits, repair_hidden = own_live_logits_hidden(
                    verify_logits[
                        :, committed_prefix_len - 1 : committed_prefix_len, :
                    ],
                    verify_hidden[
                        :, committed_prefix_len - 1 : committed_prefix_len, :
                    ],
                )
                event["capture_repair"] = "trimmed_prefix_commit"
            else:
                # Deferred correction repair (the 2.3.0 capture-commit fix,
                # ported to the trim lane): the correction is emitted now and
                # becomes the pending primary, whose KV is computed by
                # whichever forward runs next -- no dedicated one-row
                # correction forward.  Drafting needs the hidden of the token
                # BEFORE the pending primary, which is exactly the retained
                # verify row at the rejection boundary; the trim commit
                # already restored the cache to the committed prefix, the
                # same state the old correction forward ran on.
                repair_logits, repair_hidden = own_live_logits_hidden(
                    verify_logits[
                        :, committed_prefix_len - 1 : committed_prefix_len, :
                    ],
                    verify_hidden[
                        :, committed_prefix_len - 1 : committed_prefix_len, :
                    ],
                )
                pending_primary = int(rejection_correction)
                deferred_correction_repairs += 1
                event["capture_repair"] = "trimmed_prefix_pending_correction"
                event["pending_primary"] = int(rejection_correction)
        else:
            if before_verify is None:
                raise RuntimeError(
                    "capture commit failed after MTPLX_SKIP_VERIFY_SNAPSHOT=1"
                )
            event["capture_repair"] = (
                "standard_reforward" if verify_strategy == "capture_commit" else None
            )
            started_rollback = time.perf_counter()
            rollback_after_verify(
                cache, before_verify, verified_tokens=verified_token_count
            )
            elapsed_rollback = time.perf_counter() - started_rollback
            rollback_time += elapsed_rollback
            _add_timing(event, "rollback", elapsed_rollback)
            started = time.perf_counter()
            with (
                _decode_trunk_scope(vision_splice),
                model_forward_kind("repair"),
                row_stable_verify(sampler.temperature <= 0),
            ):
                if generic_compiled_target_prefix and compiled_verify_bank is not None:
                    repair_logits, repair_hidden, _repair_captures = (
                        compiled_verify_bank.forward_ar_capture(
                            mx.array([committed]),
                            cache=cache,
                            return_hidden=True,
                            hidden_variant=base_hidden_variant,
                        )
                    )
                else:
                    repair_logits, repair_hidden = rt.forward_ar(
                        mx.array([committed]),
                        cache=cache,
                        return_hidden=True,
                        hidden_variant=base_hidden_variant,
                    )
            # Deferred mode leaves the repair forward un-evaluated: cache
            # writes are lazy rebinds, so the graph stays coherent and the
            # next round's draft eval (which consumes repair_hidden) pulls it
            # before anything builds on the rebound cache arrays — the GPU
            # work overlaps the host's next-round build instead of blocking
            # here (~27ms per rejected round measured 2026-08-27).
            if not _defer_repair_eval():
                _eval(repair_logits, repair_hidden)
            elapsed_repair = time.perf_counter() - started
            target_time += elapsed_repair
            repair_time += elapsed_repair
            _add_timing(event, "repair_forward", elapsed_repair)
        if _mtp_history_uses_committed_cache(mtp_history_policy):
            assert mtp_cache is not None and cycle_mtp_offset is not None
            if qsa_mtp_precompute_active:
                if committed_from_capture or committed_from_trim:
                    authoritative_history = verify_hidden[
                        :, : max(0, len(committed) - 1), :
                    ]
                else:
                    authoritative_history = repair_hidden[
                        :, : max(0, len(committed) - 1), :
                    ]
                history_committed = committed
                if committed_from_capture and rejection_correction is not None:
                    history_committed = committed[:-1]
                    authoritative_history = verify_hidden[
                        :, : max(0, committed_prefix_len - 1), :
                    ]
                if (
                    _qwen4_draft_prog_enabled
                    and _qwen4_mtp_adv_prog is not None
                    and mtp_position_offset_for_cache(mtp_cache) is None
                    and not trace.enabled
                ):
                    _rec_t0 = time.perf_counter()
                    _, _pending_mtp_advance = _qwen4_mtp_advance.plan_and_rewind_reconcile(
                        mtp_cache,
                        cycle_offset=cycle_mtp_offset,
                        committed_tokens=history_committed,
                        primary_hidden=hidden,
                        authoritative_after_primary=authoritative_history,
                        next_hidden_contiguous_source=(
                            verify_hidden
                            if (
                                (committed_from_capture or committed_from_trim)
                                and not (
                                    committed_from_capture
                                    and rejection_correction is not None
                                )
                            )
                            else None
                        ),
                    )
                    draft_time += time.perf_counter() - _rec_t0
                else:
                    draft_time += reconcile_mtp_indexer_history(
                        mtp_cache,
                        cycle_offset=cycle_mtp_offset,
                        committed_tokens=history_committed,
                        primary_hidden=hidden,
                        authoritative_after_primary=authoritative_history,
                    )
            else:
                if (
                    _qwen4_draft_prog_enabled
                    and _qwen4_mtp_adv_prog is not None
                    and mtp_position_offset_for_cache(mtp_cache) is None
                    and not trace.enabled
                ):
                    if committed_from_capture or committed_from_trim:
                        _rec_auth = verify_hidden[:, : max(0, len(committed) - 1), :]
                    else:
                        _rec_auth = repair_hidden[:, : max(0, len(committed) - 1), :]
                    _rec_comm = committed
                    if committed_from_capture and rejection_correction is not None:
                        _rec_comm = committed[:-1]
                        _rec_auth = verify_hidden[
                            :, : max(0, committed_prefix_len - 1), :
                        ]
                    _rec_t0 = time.perf_counter()
                    _, _pending_mtp_advance = _qwen4_mtp_advance.plan_and_rewind_reconcile(
                        mtp_cache,
                        cycle_offset=cycle_mtp_offset,
                        committed_tokens=_rec_comm,
                        primary_hidden=hidden,
                        authoritative_after_primary=_rec_auth,
                        next_hidden_contiguous_source=(
                            verify_hidden
                            if (
                                (committed_from_capture or committed_from_trim)
                                and not (
                                    committed_from_capture
                                    and rejection_correction is not None
                                )
                            )
                            else None
                        ),
                    )
                    draft_time += time.perf_counter() - _rec_t0
                else:
                    _rollback_mtp_cache(mtp_cache, cycle_mtp_offset + 1)
                    history_tokens = committed[1:]
                    if committed_from_capture or committed_from_trim:
                        history_hidden = verify_hidden[
                            :, : max(0, len(committed) - 1), :
                        ]
                    else:
                        history_hidden = repair_hidden[
                            :, : max(0, len(committed) - 1), :
                        ]
                    if committed_from_capture and rejection_correction is not None:
                        history_tokens = history_tokens[:-1]
                        history_hidden = verify_hidden[
                            :, : max(0, committed_prefix_len - 1), :
                        ]
                    draft_time += append_mtp_history(
                        mtp_cache,
                        history_hidden,
                        history_tokens,
                    )
        maybe_detach_dirty_state(cache_committed_token_count)
        logits, hidden = own_live_logits_hidden(
            repair_logits[:, -1, :],
            repair_hidden[:, -1:, :],
        )
        maybe_rebase_decode_state(cache_committed_token_count)
        maybe_eval_state_roots(event, cache_committed_token_count)
        event["commit_route"] = (
            "capture_commit"
            if committed_from_capture
            else "trim_commit"
            if committed_from_trim
            else "rollback_reforward"
        )
        emit_round(event)

        if any(_is_stop(token, stop_token_ids) for token in committed):
            stop_origin = _stop_origin_for_committed(
                committed,
                stop_token_ids,
                has_correction=rejection_correction is not None,
            )
            stop_index = next(
                i for i, token in enumerate(tokens) if _is_stop(token, stop_token_ids)
            )
            tokens = tokens[: stop_index + 1]
            emit_new_tokens()
            emit_trace()
            break
        emit_new_tokens()
        emit_trace()

    if ccopy_index is not None:
        # Decode no longer reads it: keep it for the conversation's next turn.
        give_back_prompt_ngram_index(ccopy_index, ccopy_index_prompt)
    if token_callback is not None and _stream_gate.window > 0:
        # Armed-stream reconcile (F35): the trim decision is known here —
        # flush the held tail in full (no trim) or the post-trim remainder.
        streamed_token_count = min(streamed_token_count, len(tokens))
        _held_tail = [
            int(token)
            for token in tokens[streamed_token_count:]
            if not _is_stop(int(token), stop_token_ids)
        ]
        streamed_token_count = len(tokens)
        if _held_tail:
            token_callback(_held_tail)
    if first_round_snapshot is None and int(verify_calls) >= 1:
        # Single-cycle generation: the loop never reached iteration 2, so the
        # cumulative timers ARE round 1's totals. Product telemetry stays
        # complete; single_cycle marks the provenance.
        first_round_snapshot = {
            "wall_s": time.perf_counter() - decode_loop_entered_s,
            "draft_time_s": float(draft_time),
            "verify_time_s": float(verify_time),
            "verify_forward_time_s": float(verify_forward_time),
            "accept_time_s": float(accept_time),
            "verify_calls": int(verify_calls),
            "committed_tokens": len(tokens),
            "single_cycle": True,
        }
    # Stamp elapsed before the final-pending commit below: that forward is
    # session-bank bookkeeping done after the response is complete, and
    # billing it to the measured window understates MTP tok/s (AR twin at
    # its own capture_final_state tail — F31).
    elapsed = time.perf_counter() - started_all
    final_state: GenerationFinalState | None = None
    if (
        capture_final_state
        and pending_primary is not None
        and tokens
        and repetition_result is None
        and a3b_rebase_state is not None
    ):
        # The compiled A3B routes keep the accepted-prefix state in a stash
        # that only their next verify installs; the live trunk cache still
        # holds the rejected rows. A one-row forward_ar from it would land
        # the pending token on the wrong positions, so leave pending_primary
        # set: the final state below reports safe_to_commit=False and the
        # bank declines this turn (a cold/near-prefix next turn, never a
        # corrupted one).
        events.append({"final_state_capture_skipped": "a3b_rebase_pending"})
    elif (
        capture_final_state
        and pending_primary is not None
        and tokens
        and repetition_result is None
    ):
        try:
            pending_token = int(pending_primary)
            if compiled_verify_bank is not None:
                # A fully accepted window can consume the last granted row.
                # Reserve the bonus before either final cache is advanced;
                # bucket slack alone does not widen one-row attention.
                compiled_verify_bank.reserve_fixed_m4_window(
                    cache, committed_count=len(tokens) - 1, window_tokens=1, final_capture=True,
                )
            if (
                _mtp_history_uses_committed_cache(mtp_history_policy)
                and mtp_history_cache is not None
                and hidden is not None
            ):
                # After the measured window: commit_time carries it, not the
                # decode rounds' draft_time.
                commit_started = time.perf_counter()
                append_mtp_history(
                    mtp_history_cache,
                    hidden,
                    [pending_token],
                    after_decode=True,
                )
                commit_time += time.perf_counter() - commit_started
            commit_started = time.perf_counter()
            with (
                _decode_trunk_scope(vision_splice),
                row_stable_verify(sampler.temperature <= 0),
            ):
                commit_logits, commit_hidden = rt.forward_ar(
                    mx.array([[pending_token]]),
                    cache=cache,
                    return_hidden=True,
                    hidden_variant=base_hidden_variant,
                )
            _eval(commit_logits, commit_hidden)
            elapsed_commit_forward = time.perf_counter() - commit_started
            target_time += elapsed_commit_forward
            commit_time += elapsed_commit_forward
            logits, hidden = own_live_logits_hidden(
                commit_logits[:, -1, :],
                commit_hidden[:, -1:, :],
            )
            pending_primary = None
            detach_capture_committed_state(len(tokens))
            maybe_detach_dirty_state(len(tokens))
            maybe_rebase_decode_state(len(tokens))
            maybe_eval_state_roots({"final_pending_commit": True}, len(tokens))
        except Exception as exc:  # capture only — never lose a finished response
            # pending_primary stays set, so the final state below reports
            # safe_to_commit=False and the bank refuses it; the completed
            # response itself is untouched.
            events.append({"final_state_capture_error": str(exc)})
            print(
                f"[mtplx] MTP final-pending commit failed ({exc}); response "
                "preserved, session-bank commit skipped for this turn",
                file=sys.stderr,
            )
    if mtp_history_cache is not None:
        if _pending_mtp_advance is not None:
            commit_time += flush_pending_mtp_advance(mtp_history_cache, after_decode=True)
        # The generation's last writes have no draft after them, and a rebase
        # may have installed a cache with a lazy prefill append; the session
        # bank snapshots this cache next and a warm turn resumes it.
        mtp_history_final_settle_time_s += settle_mtp_history(mtp_history_cache)

    if isinstance(adaptive_policy, _adaptive_ev_depth.AdaptiveEVDepthController):
        adaptive_policy.commit_to_seed_cache()
    emit_trace(force=True, final=True)
    compiled_verify_report: dict[str, Any] | None = None
    if a3b_target_prefix_route is not None:
        compiled_verify_report = a3b_target_prefix_route.final_report(
            # Corrections are deferred into rebased M2 verifies; repair_m1 is
            # never dispatched, so m1_calls reports the truth: zero.
            verify_calls=verify_calls,
            repair_calls=correction_tokens - deferred_correction_repairs,
        )
        a3b_target_prefix_route.demote()
    elif compiled_verify_bank is not None:
        if _round_lane is not None or _round_lane_admission:
            compiled_verify_bank.stats["round_program"] = (
                _round_lane.report() if _round_lane is not None else dict(_round_lane_admission)
            )
        compiled_verify_report = compiled_verify_bank.to_dict()
        # Demotion is after the decode timing window. Report its complete
        # cost, including evaluated publication copies, in the request stats.
        demote_started = time.perf_counter()
        # One-copy store: the banks hand their buffers back whole; the session
        # bank keeps the conversation as a lease, so no compact copy is made
        # for it (graphbank TensorOffsetQSACache.demote).
        compiled_verify_bank.demote(
            cache,
            compact=capture_final_state and pending_primary is None and repetition_result is None,
            keep_capacity=one_copy_runtime(rt),
        )
        if "returned_temporary_bytes" in compiled_verify_bank.stats:
            compiled_verify_report["returned_temporary_bytes"] = compiled_verify_bank.stats["returned_temporary_bytes"]
        compiled_verify_report["demote_time_s"] = time.perf_counter() - demote_started
        # What this request's accept reads and draft reads launched (exact on
        # the serial scheduler; the totals are the process's).
        compiled_verify_report["round_reads"] = _round_reads_since(_round_reads_before)
        # Draft steps the compiled draft program served this request, its
        # checks, and the eager steps by reason (mtplx/draft_program.py).
        _draft_program_now = _draft_program.report()
        compiled_verify_report["draft_program"] = {
            "admission": _draft_program_admission.get("reason"),
            "steps": _draft_program_now["steps"] - _draft_program_before["steps"],
            "checks": _draft_program_now["checks"] - _draft_program_before["checks"],
            # Checks whose outputs were the eager step's bit for bit, and the
            # largest relative distance any check of this process has seen
            # (class B: logits and next hidden within the check's tolerance).
            "checks_bit_identical": _draft_program_now["checks_bit_identical"]
            - _draft_program_before["checks_bit_identical"],
            "check_max_relative_process": _draft_program_now["check_max_relative"],
            # The most a check saw the kept share able to move, in the
            # sampler's terms (total variation between the two drafts).
            "check_max_total_variation_process": _draft_program_now["check_max_total_variation"],
            "eager_steps": {
                reason: count - int(_draft_program_before["declined"].get(reason, 0))
                for reason, count in _draft_program_now["declined"].items()
                if count - int(_draft_program_before["declined"].get(reason, 0))
            },
        }
        if _draft_site_base is not None:
            # The draft step's replay site: steps replayed, recorded, checked.
            compiled_verify_report["draft_program"]["native_engine"] = _draft_program.draft_site(
                rt
            ).report(since=_draft_site_base)
        if _draft_shortlist_state is not None:
            compiled_verify_report["draft_shortlist"] = _draft_shortlist_state.report()
        if _env_truthy("MTPLX_COMPILED_VERIFY_STATS"):
            try:
                print(
                    "[mtplx] compiled-verify stats "
                    + json.dumps(compiled_verify_report),
                    file=sys.stderr,
                    flush=True,
                )
            except Exception:
                pass
    # Disarm the FR-Spec head's compact-row stash.  The head is model-scoped,
    # not request-scoped, so leaving it armed would keep one unevaluated
    # scatter graph alive between requests.  A raise before this point leaves
    # it armed with at most one stale entry, which the next claim clears and
    # which `take_prescatter_row`'s identity check can never mis-consume.
    _qwen4_draft_k20_prescatter_release(_draft_k20_prescatter_plan)
    _qwen4_sampled_chain.release(_sampled_chain_compact_plan)
    _vocab_guard_report: dict[str, object] = {}
    if _vocab_guard is not None:
        _vocab_guard.observe(tokens)
        _vocab_guard_report = _vocab_guard.close()
        if _sampled_chain_full_reason is not None:
            _vocab_guard_report["full_head_chain"] = f"declined:{_sampled_chain_full_reason}"
        elif _sampled_chain_full_plan is not None:
            _vocab_guard_report["full_head_chain"] = "installed"
    if constraint is not None:
        # Final sync so `completed` reflects every committed token (the loop
        # may exit between the per-cycle sync and the last commit).
        constraint.advance_many(tokens[constraint_synced_tokens:])
        constraint_synced_tokens = len(tokens)
    finish_reason = (
        "stop"
        if repetition_result is not None
        or any(_is_stop(token, stop_token_ids) for token in tokens)
        # A grammar-terminal exit is a completed document, not truncation.
        or (constraint is not None and constraint.stopped)
        else "length"
    )
    if finish_reason != "stop":
        stop_origin = None
    elif repetition_result is not None:
        stop_origin = "repetition_stop"
    elif stop_origin is None:
        stop_origin = (
            "grammar_terminal"
            if (
                constraint is not None
                and constraint.stopped
                and not any(_is_stop(token, stop_token_ids) for token in tokens)
            )
            else "unknown"
        )
    if capture_final_state:
        final_state = GenerationFinalState(
            final_trunk_cache=cache,
            final_logits=logits,
            final_hidden=hidden,
            final_committed_mtp_cache=mtp_history_cache,
            generated_token_ids=tuple(int(token) for token in tokens),
            safe_to_commit=pending_primary is None and repetition_result is None,
            finish_reason=finish_reason,
            mtp_history_policy=mtp_history_policy,
            mtp_history_window_tokens=int(prompt_state.mtp_history_window_tokens),
            # The LIVE base, not the prompt-state one: live resets advance it,
            # and the bank must hand the next turn a base that matches the
            # committed cache it stores.
            mtp_history_position_base=int(mtp_history_position_base),
            prompt_gdn_boundaries=tuple(prompt_state.gdn_boundaries or ()),
        )
    reject_path_counts, repair_time_by_reject_depth = _reject_repair_breakdown(events)
    _forkev_snapshot: dict[str, object] = {}
    if _forkev is not None:
        # Close the fork-EV shadow ledger: a hit still awaiting its next-round
        # resolution resolves to saved=0 (stream ended; conservative), then
        # emit the greppable one-liner Δ-telemetry-style for serve-log reads.
        try:
            _forkev.finalize()
            _forkev_snapshot = _forkev.snapshot()
            print(_forkev.stderr_summary(), file=sys.stderr, flush=True)
        except Exception:  # noqa: BLE001 — telemetry never breaks decode
            _forkev_snapshot = {"enabled": True, "errors": _forkev.errors + 1}
    if _smode_session is not None:
        _smode_session.compress_gdn_states_dv(cache, stage="post_decode")

    if _v3_c2f_head is not None and _v3_c2f_base is not None:
        _c2f_now = _v3_c2f_head.stats()
        _c2f_calls = int(_c2f_now["calls"]) - int(_v3_c2f_base["calls"])
        _c2f_hits = int(_c2f_now["fast_path_hits"]) - int(_v3_c2f_base["fast_path_hits"])
        _c2f_fb = int(_c2f_now["full_fallbacks"]) - int(_v3_c2f_base["full_fallbacks"])
        _v3_c2f_receipt: dict[str, object] = {
            **_v3_c2f_install,
            "calls": _c2f_calls,
            "fast_path_hits": _c2f_hits,
            "fast_path_rate": round(_c2f_hits / _c2f_calls, 6) if _c2f_calls else 0.0,
            "full_fallbacks": _c2f_fb,
            "full_fallbacks_mass": int(_c2f_now["full_fallbacks_mass"])
            - int(_v3_c2f_base["full_fallbacks_mass"]),
            "full_fallbacks_margin": int(_c2f_now["full_fallbacks_margin"])
            - int(_v3_c2f_base["full_fallbacks_margin"]),
            "full_fallbacks_guard": int(_c2f_now["full_fallbacks_guard"])
            - int(_v3_c2f_base["full_fallbacks_guard"]),
            "avg_shortlist_mass": float(_c2f_now["avg_shortlist_mass"]),
            "coarse_vocab_bytes": int(_c2f_now["coarse_vocab_bytes"]),
        }
    else:
        _v3_c2f_receipt = dict(_v3_c2f_install)

    _lc_slot_stats = _lookup_slot.stats() if _lookup_slot is not None else {}
    _v3_lookup_receipt: dict[str, object] = {
        "enabled": bool(_v3_lookup_active or _lc_rounds > 0),
        "disabled_reason": _lc_disabled_reason,
        "adaptive_depth_default": bool(_V3_ADAPTIVE_DEPTH_DEFAULT),
        "fixed_depth_baseline": int(_V3_LOOKUP_FIXED_DEPTH),
        "probes": int(_lc_slot_stats.get("queries", 0)),
        "queries": int(_lc_slot_stats.get("queries", 0)),
        "hits": int(_lc_slot_stats.get("hits", 0)),
        "hit_rate": float(_lc_slot_stats.get("hit_rate", 0.0)),
        "rounds": int(_lc_rounds),
        "drafted_tokens": int(_lc_drafted),
        "accepted_tokens": int(_lc_accepted),
        "prompt_hits": int(_lc_prompt_hits),
        "self_hits": int(_lc_self_hits),
        "zero_gpu_draft_dispatches": int(_lc_zero_draft_dispatches),
        "b5_pre_draw_selections": int(_lc_b5_pre_draw_selections),
        "suspensions": int(_lc_suspensions),
        "memory_bytes": int(_lc_slot_stats.get("memory_bytes", 0)),
    }
    _v3_verifier_receipt: dict[str, object] = {
        "compute_mode": _compute_mode_label(_resolved_compute_mode),
        "rounds": int(_v3_verifier_stats["rounds"]),
        "relaxed_enabled": bool(_v3_verifier_stats["relaxed_enabled"]),
        "relaxed_accepts": int(_v3_verifier_stats["relaxed_accepts"]),
        "exact_accepts": int(_v3_verifier_stats["exact_accepts"]),
        "total_kl_nats": round(float(_v3_verifier_stats["total_kl_nats"]), 6),
        "max_round_kl_nats": round(float(_v3_verifier_stats["max_round_kl_nats"]), 6),
        "max_round_tv": round(float(_v3_verifier_stats["max_round_tv"]), 6),
        "kl_budget_clamps": int(_v3_verifier_stats["kl_budget_clamps"]),
        "kl_fallback_rounds": int(_v3_verifier_stats["kl_fallback_rounds"]),
        "fp64_confirmations": int(_v3_verifier_stats["fp64_confirmations"]),
        "proposal_sources": dict(_v3_verifier_stats["proposal_sources"]),
    }
    _v3_moe_receipt = _v3_moe_panel_receipt(_v3_moe_stats, _v3_moe_base)
    _v3_smode_receipt = (
        _smode_session.receipt(_v3_verifier_receipt)
        if _smode_session is not None
        else _lossless_smode_receipt()
    )
    _v3_cov_dict = _round_coverage.to_dict()
    _v3_runtime_receipt: dict[str, object] = {
        "compute_mode": _compute_mode_label(_resolved_compute_mode),
        **_v3_cov_dict,
        "v3_coordinator_available": bool(_v3_coordinator.available),
        "v3_dense_wiring": _v3_dense_wiring_receipt,
        "v3_grammar_routes": dict(_v3_grammar_route_counts),
        "smode_pipelines_built": int(_v3_smode_receipt.get("smode_pipelines_built", 0)),
        "smode_bytes_allocated": int(_v3_smode_receipt.get("smode_bytes_allocated", 0)),
    }

    stats = GenerationStats(
        mode="mtpk",
        fixed_m4_admission=fixed_m4_admission,
        compiled_verify_admission=compiled_verify_admission,
        demotions=_demotions_since(_demotions_at_start),
        forkev=_forkev_snapshot,
        constraint_active=constraint is not None,
        constraint_completed=(
            constraint.completed if constraint is not None else None
        ),
        constraint_masked_steps=(
            constraint.masked_steps if constraint is not None else 0
        ),
        constraint_mask_time_s=(
            constraint.mask_time_s if constraint is not None else 0.0
        ),
        generated_tokens=len(tokens),
        elapsed_s=elapsed,
        **_generation_rate_fields(
            generated_tokens=len(tokens),
            elapsed_s=elapsed,
            prompt_eval_time_s=prompt_eval_time,
            cache_restore_time_s=prompt_state.cache_restore_time_s,
            non_decode_extra_s=(
                max(
                    0.0,
                    prompt_state_total_time_s
                    - float(prompt_state.prompt_eval_time_s or 0.0)
                    - float(prompt_state.cache_restore_time_s or 0.0),
                )
                + float(pre_first_token_setup_s)
            ),
        ),
        accepted_drafts=accepted,
        rejected_drafts=rejected,
        drafted_tokens=drafted,
        verify_time_s=verify_time,
        verify_forward_time_s=verify_forward_time,
        verify_eval_time_s=verify_eval_time,
        verify_logits_eval_time_s=verify_logits_eval_time,
        verify_hidden_eval_time_s=verify_hidden_eval_time,
        verify_joint_eval_time_s=verify_joint_eval_time,
        verify_target_distribution_time_s=verify_target_distribution_time,
        target_distribution_materialized_rows=target_distribution_materialized_rows,
        target_distribution_materialized_windows=target_distribution_materialized_windows,
        target_distribution_share=(
            verify_target_distribution_time / verify_time if verify_time > 0 else 0.0
        ),
        lazy_bonus_verify_calls=lazy_bonus_verify_calls,
        lazy_bonus_commit_time_s=lazy_bonus_commit_time,
        verify_eval_unattributed_time_s=verify_eval_unattributed_time,
        verify_hidden_mode=verify_hidden_mode,
        draft_sampler_adaptive_dtemp=(
            _dtemp_controller.summary()
            if _dtemp_controller is not None
            else _dtemp_telemetry
        ),
        draft_time_s=draft_time,
        target_forward_time_s=target_time,
        prompt_eval_time_s=prompt_eval_time,
        prompt_tps=(
            prompt_state.suffix_tokens / prompt_eval_time
            if prompt_eval_time > 0
            else 0.0
        ),
        prompt_target_prefill_time_s=prompt_target_prefill_time,
        prompt_mtp_history_time_s=prompt_state.prompt_mtp_history_time_s,
        cache_restore_time_s=prompt_state.cache_restore_time_s,
        prompt_target_prefill_tok_s=(
            prompt_state.suffix_tokens / prompt_target_prefill_time
            if prompt_target_prefill_time > 0
            else 0.0
        ),
        prompt_mtp_history_tok_s=(
            prompt_state.suffix_tokens / prompt_state.prompt_mtp_history_time_s
            if prompt_state.prompt_mtp_history_time_s > 0
            else 0.0
        ),
        mtp_history_policy=mtp_history_policy,
        mtp_history_window_tokens=int(prompt_state.mtp_history_window_tokens),
        mtp_history_position_base=int(mtp_history_position_base),
        mtp_history_live_resets=int(mtp_history_live_resets),
        mtp_history_live_reset_threshold=int(mtp_history_live_reset_threshold),
        cached_tokens=prompt_state.cached_tokens,
        new_prefill_tokens=prompt_state.suffix_tokens,
        session_cache_hit=prompt_state.cache_hit,
        cache_source=prompt_state.cache_source,
        ssd_cache_hit=prompt_state.ssd_cache_hit,
        ssd_cached_tokens=prompt_state.ssd_cached_tokens,
        ssd_restore_s=prompt_state.ssd_restore_s,
        ssd_suffix_tokens=prompt_state.suffix_tokens if prompt_state.ssd_cache_hit else 0,
        cache_miss_reason=prompt_state.cache_miss_reason,
        session_restore_mode=prompt_state.restore_mode,
        session_prompt_prefix_bank_commit=prompt_prefix_bank_commit,
        session_prefill_store=dict(
            getattr(prompt_state, "prefill_store_snapshot", None) or {}
        ),
        pre_first_token_setup_s=float(pre_first_token_setup_s),
        session_restore_served=dict(
            getattr(prompt_state, "restore_served", None) or {}
        ),
        session_checkpoints=dict(
            getattr(prompt_state, "checkpoint_coverage", None) or {}
        ),
        prefill_forwards=dict(getattr(prompt_state, "prefill_forwards", None) or {}),
        prompt_state_total_time_s=float(prompt_state_total_time_s),
        prompt_state_unattributed_time_s=float(
            max(
                0.0,
                prompt_state_total_time_s
                - float(prompt_state.prompt_eval_time_s or 0.0)
                - float(prompt_state.cache_restore_time_s or 0.0)
                - float(
                    (getattr(prompt_state, "prefill_store_snapshot", None) or {}).get(
                        "elapsed_s"
                    )
                    or 0.0
                ),
            )
        ),
        first_primary_sample_time_s=float(first_primary_sample_time_s),
        first_round=dict(first_round_snapshot or {}),
        snapshot_time_s=snapshot_time,
        accept_time_s=accept_time,
        rollback_time_s=rollback_time,
        repair_time_s=repair_time,
        commit_time_s=commit_time,
        capture_commit_time_s=capture_commit_time,
        mtp_history_materialize_every=mtp_history_materialize_every,
        mtp_history_materialize_events=mtp_history_materialize_events,
        mtp_history_append_settle_time_s=mtp_history_append_settle_time_s,
        mtp_history_final_settle_time_s=mtp_history_final_settle_time_s,
        clear_cache_every=clear_cache_every,
        clear_cache_events=clear_cache_events,
        clear_cache_time_s=clear_cache_time_s,
        trunk_cache_materialize_every=trunk_cache_materialize_every,
        trunk_cache_materialize_events=trunk_cache_materialize_events,
        trunk_cache_materialize_time_s=trunk_cache_materialize_time_s,
        dirty_detach_components=dirty_detach_enabled_components,
        dirty_detach_mode=dirty_detach_mode,
        dirty_detach_gdn_every=dirty_detach_cadences["gdn"],
        dirty_detach_conv_every=dirty_detach_cadences["conv"],
        dirty_detach_attn_every=dirty_detach_cadences["attn"],
        dirty_detach_events=dirty_detach_events,
        dirty_detach_time_s=dirty_detach_time_s,
        dirty_detach_arrays=dirty_detach_arrays,
        dirty_detach_bytes=dirty_detach_bytes,
        live_output_detach_enabled=live_output_detach_enabled,
        live_output_detach_mode=live_output_detach_mode,
        live_output_detach_events=live_output_detach_events,
        live_output_detach_time_s=live_output_detach_time_s,
        live_output_detach_arrays=live_output_detach_arrays,
        live_output_detach_bytes=live_output_detach_bytes,
        state_rebase_every=state_rebase_every,
        state_rebase_events=state_rebase_events,
        state_rebase_time_s=state_rebase_time_s,
        state_root_eval_enabled=state_root_eval_enabled,
        state_root_eval_include_mtp=state_root_eval_include_mtp,
        state_root_eval_events=state_root_eval_events,
        state_root_eval_time_s=state_root_eval_time_s,
        state_root_eval_arrays=state_root_eval_arrays,
        capture_commit_detach_components=capture_commit_detach_enabled_components,
        capture_commit_detach_mode=capture_commit_detach_mode,
        capture_commit_detach_gdn_every=capture_commit_detach_cadences["gdn"],
        capture_commit_detach_conv_every=capture_commit_detach_cadences["conv"],
        capture_commit_detach_events=capture_commit_detach_events,
        capture_commit_detach_time_s=capture_commit_detach_time_s,
        capture_commit_detach_arrays=capture_commit_detach_arrays,
        capture_commit_detach_bytes=capture_commit_detach_bytes,
        trace_accounting_time_s=trace_accounting_time_s,
        decode_trace_path=str(trace.path) if trace.path is not None else None,
        decode_trace_run_id=trace.run_id if trace.enabled else None,
        bonus_time_s=bonus_time,
        online_hidden_corrector_time_s=online_hidden_corrector_time,
        peak_memory_bytes=mx.get_peak_memory(),
        speculative_depth=speculative_depth,
        requested_speculative_depth=requested_speculative_depth,
        long_context_mtp_depth_policy=long_context_depth_policy,
        accepted_by_depth=accepted_by_depth,
        drafted_by_depth=drafted_by_depth,
        accept_probability_sum_by_depth=accept_probability_sum_by_depth,
        mean_accept_probability_by_depth=_mean_accept_probability_by_depth(
            accept_probability_sum_by_depth,
            drafted_by_depth,
        ),
        bonus_tokens=bonus_tokens,
        correction_tokens=correction_tokens,
        verify_calls=verify_calls,
        finish_stop_origin=stop_origin,
        context_copy_active=bool(ccopy_active),
        context_copy_probes=ccopy_probes,
        context_copy_rounds=ccopy_rounds,
        context_copy_drafted_tokens=ccopy_drafted,
        context_copy_accepted_blocks=ccopy_blocks_accepted,
        context_copy_accepted_tokens=ccopy_accepted,
        context_copy_suspensions=ccopy_suspensions,
        context_copy_capacity_growths=ccopy_capacity_growths,
        context_copy_suspended=len(tokens) < ccopy_suspend_until,
        context_copy_backoff_tokens=ccopy_backoff if ccopy_index is not None else 0,
        context_copy_disabled_reason=ccopy_disabled_reason,
        context_copy_index_reused_tokens=int(_ccopy_index_reused),
        a3b_route_declined=a3b_route_declined,
        sampled_draft_chain_rounds=_sampled_chain_rounds,
        sampled_draft_chain_cuts=_sampled_chain_cuts,
        sampled_draft_chain_status=_sampled_chain_status,
        compact_vocabulary_guard=_vocab_guard_report,
        sampled_draft_chain_gate=(
            _sampled_chain_gate_table.to_dict()
            if _sampled_chain_gate_table is not None
            else {}
        ),
        graphbank={
            **(graphbank.to_dict() if graphbank is not None else {}),
            **(
                {"compiled_verify": compiled_verify_report}
                if compiled_verify_report is not None
                else {}
            ),
        },
        reject_path_counts=reject_path_counts,
        repair_time_by_reject_depth_s=repair_time_by_reject_depth,
        deferred_correction_repairs=deferred_correction_repairs,
        online_correction_cache={
            "enabled": online_correction_cache,
            "prompt_enabled": prompt_correction_cache,
            "hits": correction_cache_hits,
            "stores": correction_cache_stores,
            "entries": len(correction_cache),
            "key_policy": online_correction_cache_key,
            "prompt_hits": prompt_correction_cache_hits,
            "prompt_stores": int(prompt_seed_stats.get("stores", 0)),
            "prompt_collisions": int(prompt_seed_stats.get("collisions", 0)),
            "prompt_skipped": int(prompt_seed_stats.get("skipped", 0)),
            "prompt_min_depth": prompt_correction_cache_min_depth,
        },
        adapter_ensemble_q={
            "enabled": adapter_ensemble_q,
            "epsilon": float(adapter_ensemble_epsilon),
            "min_depth": int(adapter_ensemble_min_depth),
            "calls": adapter_ensemble_calls,
            "changed": adapter_ensemble_changed,
            "base_selected": adapter_ensemble_base_selected,
            "adapter_selected": adapter_ensemble_adapter_selected,
            "shared_selected": adapter_ensemble_shared_selected,
            "fallbacks": adapter_ensemble_fallbacks,
        },
        mtp_topk_reranker={
            "enabled": mtp_topk_reranker is not None,
            "calls": topk_reranker_calls,
            "changed": topk_reranker_changed,
            "fallbacks": topk_reranker_fallbacks,
            "selected_rank_sum": topk_reranker_selected_rank_sum,
            "mean_selected_rank": (
                topk_reranker_selected_rank_sum / topk_reranker_calls
                if topk_reranker_calls
                else None
            ),
            **(mtp_topk_reranker.to_dict() if mtp_topk_reranker is not None else {}),
        },
        draft_core={
            "requested": draft_core,
            "device_d2_calls": device_d2_calls,
            "device_d2_fallbacks": device_d2_fallbacks,
            "device_d2_compile_time_s": device_d2_compile_time,
            "device_calls": device_core_calls,
            "device_fallbacks": device_core_fallbacks,
            "device_compile_time_s": device_core_compile_time,
            "greedy_confidence_sync_calls": greedy_confidence_sync_calls,
            "greedy_confidence_token_reuses": greedy_confidence_token_reuses,
        },
        draft_k20_prescatter=_draft_k20_prescatter_receipt,
        owned_recurrent_state=owned_recurrent_state_stats(cache),
        owned_attn_kv=tail_owned_attention_kv_stats(cache),
        repetition_stop_triggered=repetition_result is not None,
        repetition_stop_reason=(
            repetition_result.reason if repetition_result is not None else None
        ),
        repetition_stop_block_tokens=(
            0 if repetition_result is None else repetition_result.block_tokens
        ),
        repetition_stop_repeats=(
            0 if repetition_result is None else repetition_result.repeats
        ),
        repetition_stop_trimmed_tokens=(
            0 if repetition_result is None else repetition_result.repeated_tokens
        ),
        repetition_stop_raw_tokens=(
            0
            if repetition_result is None
            else len(tokens) + repetition_result.repeated_tokens
        ),
        memory_stop=memory_stop,
        loop_guard=(_loop_guard.summary() if _loop_guard is not None else {}),
        thinking_guard=(
            _thinking_guard.summary() if _thinking_guard is not None else {}
        ),
        compute_mode=_compute_mode_label(_resolved_compute_mode),
        total_rounds=int(_round_coverage.total_rounds),
        native_rounds=int(_round_coverage.native_rounds),
        native_round_pct=round(float(_round_coverage.native_round_pct), 2),
        top_decline_reason=_round_coverage.top_decline_reason,
        round_decline_counters=dict(_round_coverage.decline_counters),
        v3_lookup_chain=_v3_lookup_receipt,
        v3_coarse_to_fine=_v3_c2f_receipt,
        v3_moe_panel=_v3_moe_receipt,
        v3_verifier=_v3_verifier_receipt,
        v3_smode=_v3_smode_receipt,
        v3_runtime_receipt=_v3_runtime_receipt,
        events=events,
    )
    _attach_runtime_diagnostics(stats, rt, counter_start)
    draft_replay.finish(rt, prompt_ids, tokens, events)
    return GenerationOutput(
        tokens=tokens,
        text=_decode(rt.tokenizer, _strip_terminal_stop(tokens, stop_token_ids)),
        stats=stats,
        final_state=final_state,
        finish_reason=finish_reason,
        first_token_logprobs=first_logprobs,
    )


def generate_mtpa(
    rt: MTPLXRuntime,
    prompt_ids: list[int],
    *,
    max_tokens: int,
    sampler: SamplerConfig,
    max_depth: int,
    seed: int = 0,
    stop_token_ids: set[int] | None = None,
    mtp_hidden_variant: str = "post_norm",
    mtp_cache_policy: str = "persistent",
    draft_sampler: SamplerConfig | None = None,
    min_depth: int = 1,
    start_depth: int = 1,
    increase_after: int = 4,
    decrease_after: int = 1,
) -> GenerationOutput:
    """Generate with a simple adaptive native-MTP depth policy."""
    if not rt.mtp_enabled:
        raise RuntimeError("generate_mtpa requires an MTP-enabled runtime")
    if max_depth < 1:
        raise ValueError("max_depth must be >= 1")
    if mtp_cache_policy not in {"persistent", "fresh"}:
        raise ValueError("mtp_cache_policy must be 'persistent' or 'fresh'")

    counter_start = _runtime_counter_snapshot(rt)
    rng = np.random.default_rng(seed)
    draft_sampler = _effective_draft_sampler(sampler, draft_sampler)
    policy = AdaptiveDepthPolicy(
        max_depth=max_depth,
        min_depth=min_depth,
        start_depth=start_depth,
        increase_after=increase_after,
        decrease_after=decrease_after,
    )
    stop_token_ids = (
        _default_stop_tokens(rt.tokenizer) if stop_token_ids is None else stop_token_ids
    )
    started_all = time.perf_counter()
    cache, logits, hidden, target_time = _prefill(rt, prompt_ids, return_hidden=True)
    prompt_eval_time = target_time
    tokens: list[int] = []
    events: list[dict] = []
    accepted = rejected = drafted = 0
    accepted_by_depth = [0 for _ in range(max_depth)]
    drafted_by_depth = [0 for _ in range(max_depth)]
    accept_probability_sum_by_depth = [0.0 for _ in range(max_depth)]
    draft_time = verify_time = 0.0
    snapshot_time = accept_time = rollback_time = repair_time = 0.0

    step = 0
    while len(tokens) < max_tokens:
        primary, _ = _sample_from_logits(logits[0], sampler, rng)
        planned_depth = policy.current_depth
        event = {
            "step": step,
            "primary": primary,
            "depth": planned_depth,
            "max_depth": max_depth,
            "drafts": [],
            "accepted_depths": 0,
            "rejected_at_depth": None,
        }
        step += 1
        tokens.append(primary)
        if len(tokens) >= max_tokens or _is_stop(primary, stop_token_ids):
            events.append(event)
            break

        cycle_depth = min(planned_depth, max_tokens - len(tokens))
        draft_tokens: list[int] = []
        draft_probs: list[np.ndarray | SparseDistribution | None] = []
        mtp_cache = rt.make_mtp_cache() if mtp_cache_policy == "persistent" else None
        draft_hidden = hidden
        next_token = primary

        for depth_index in range(cycle_depth):
            step_mtp_cache = (
                mtp_cache if mtp_cache_policy == "persistent" else rt.make_mtp_cache()
            )
            started = time.perf_counter()
            draft_logits, draft_hidden_next = rt.draft_mtp(
                draft_hidden,
                mx.array([[next_token]]),
                mtp_cache=step_mtp_cache,
                return_hidden=True,
                mtp_hidden_variant=mtp_hidden_variant,
            )
            draft_token, draft_q = _sample_draft_from_logits(
                draft_logits[:, -1, :][0],
                draft_sampler,
                rng,
                need_distribution=sampler.temperature > 0,
            )
            elapsed_draft = time.perf_counter() - started
            draft_time += elapsed_draft
            draft_tokens.append(draft_token)
            draft_probs.append(draft_q)
            draft_hidden = draft_hidden_next[:, -1:, :]
            next_token = draft_token
            drafted += 1
            drafted_by_depth[depth_index] += 1
            event["drafts"].append(
                {
                    "depth": depth_index + 1,
                    "token": draft_token,
                    "timing_s": {"draft": elapsed_draft},
                }
            )

        started = time.perf_counter()
        before_verify = snapshot_untrimmable_cache(cache)
        elapsed_snapshot = time.perf_counter() - started
        snapshot_time += elapsed_snapshot
        _add_timing(event, "snapshot", elapsed_snapshot)
        verify_input = [primary] + draft_tokens
        started = time.perf_counter()
        with (
            attention_phase("decode_verify"),
            row_stable_verify(sampler.temperature <= 0),
        ):
            verify_logits, verify_hidden = rt.forward_ar(
                mx.array([verify_input]),
                cache=cache,
                return_hidden=True,
            )
        _eval(verify_logits, verify_hidden)
        elapsed_verify = time.perf_counter() - started
        verify_time += elapsed_verify
        target_time += elapsed_verify

        accepted_count = 0
        rejection_correction: int | None = None
        started_accept = time.perf_counter()
        for depth_index, draft_token in enumerate(draft_tokens):
            target_logits_for_draft = verify_logits[:, depth_index, :]
            if sampler.temperature <= 0:
                target_token = int(
                    mx.argmax(target_logits_for_draft[0], axis=-1).item()
                )
                accepted_now = draft_token == target_token
                accept_prob = 1.0 if accepted_now else 0.0
                correction = target_token
            else:
                target_p = _distribution_from_mlx_logits(
                    target_logits_for_draft[0], sampler
                )
                draft_q = draft_probs[depth_index]
                if draft_q is None:
                    raise RuntimeError("non-greedy MTP requires draft distributions")
                accept_prob = compute_acceptance_probability(
                    target_p, draft_q, draft_token
                )
                accepted_now = float(rng.random()) <= accept_prob
                correction = (
                    draft_token
                    if accepted_now
                    else sample_from_distribution(
                        residual_distribution(target_p, draft_q), rng
                    )
                )

            event["drafts"][depth_index]["accepted"] = accepted_now
            event["drafts"][depth_index]["accept_probability"] = float(accept_prob)
            event["drafts"][depth_index]["correction"] = int(correction)
            accept_probability_sum_by_depth[depth_index] += float(accept_prob)

            if accepted_now:
                accepted += 1
                accepted_count += 1
                accepted_by_depth[depth_index] += 1
                if _is_stop(draft_token, stop_token_ids):
                    break
                continue

            rejected += 1
            event["rejected_at_depth"] = depth_index + 1
            if sampler.temperature > 0:
                rejection_correction = int(correction)
            break
        elapsed_accept = time.perf_counter() - started_accept
        accept_time += elapsed_accept
        _add_timing(event, "accept", elapsed_accept)

        event["accepted_depths"] = accepted_count
        event["policy"] = policy.observe(
            attempted_depth=cycle_depth,
            accepted_depths=accepted_count,
        )

        if accepted_count == len(draft_tokens):
            tokens.extend(draft_tokens)
            logits = verify_logits[:, len(draft_tokens), :]
            hidden = verify_hidden[:, -1:, :]
            events.append(event)
            if any(_is_stop(token, stop_token_ids) for token in draft_tokens):
                tokens = _truncate_after_first_stop(tokens, stop_token_ids)
                break
            continue

        committed = [primary] + draft_tokens[:accepted_count]
        if rejection_correction is not None:
            committed.append(rejection_correction)
        tokens.extend(committed[1:])

        started_rollback = time.perf_counter()
        rollback_after_verify(cache, before_verify, verified_tokens=len(verify_input))
        elapsed_rollback = time.perf_counter() - started_rollback
        rollback_time += elapsed_rollback
        _add_timing(event, "rollback", elapsed_rollback)
        started = time.perf_counter()
        with (
            attention_phase("decode_verify"),
            row_stable_verify(sampler.temperature <= 0),
        ):
            repair_logits, repair_hidden = rt.forward_ar(
                mx.array([committed]),
                cache=cache,
                return_hidden=True,
            )
        _eval(repair_logits, repair_hidden)
        elapsed_repair = time.perf_counter() - started
        target_time += elapsed_repair
        repair_time += elapsed_repair
        _add_timing(event, "repair_forward", elapsed_repair)
        logits = repair_logits[:, -1, :]
        hidden = repair_hidden[:, -1:, :]
        events.append(event)

        if any(_is_stop(token, stop_token_ids) for token in committed):
            stop_index = next(
                i for i, token in enumerate(tokens) if _is_stop(token, stop_token_ids)
            )
            tokens = tokens[: stop_index + 1]
            break

    elapsed = time.perf_counter() - started_all
    stats = GenerationStats(
        mode="mtpa",
        generated_tokens=len(tokens),
        elapsed_s=elapsed,
        **_generation_rate_fields(
            generated_tokens=len(tokens),
            elapsed_s=elapsed,
            prompt_eval_time_s=prompt_eval_time,
        ),
        accepted_drafts=accepted,
        rejected_drafts=rejected,
        drafted_tokens=drafted,
        verify_time_s=verify_time,
        draft_time_s=draft_time,
        target_forward_time_s=target_time,
        prompt_eval_time_s=prompt_eval_time,
        prompt_tps=(
            len(prompt_ids) / prompt_eval_time if prompt_eval_time > 0 else 0.0
        ),
        prompt_target_prefill_time_s=prompt_eval_time,
        prompt_target_prefill_tok_s=(
            len(prompt_ids) / prompt_eval_time if prompt_eval_time > 0 else 0.0
        ),
        snapshot_time_s=snapshot_time,
        accept_time_s=accept_time,
        rollback_time_s=rollback_time,
        repair_time_s=repair_time,
        peak_memory_bytes=mx.get_peak_memory(),
        speculative_depth=max_depth,
        accepted_by_depth=accepted_by_depth,
        drafted_by_depth=drafted_by_depth,
        accept_probability_sum_by_depth=accept_probability_sum_by_depth,
        mean_accept_probability_by_depth=_mean_accept_probability_by_depth(
            accept_probability_sum_by_depth,
            drafted_by_depth,
        ),
        events=events,
    )
    _attach_runtime_diagnostics(stats, rt, counter_start)
    finish_reason = _finish_reason_from_tokens(
        tokens,
        stop_token_ids=stop_token_ids,
        max_tokens=max_tokens,
    )
    return GenerationOutput(
        tokens=tokens,
        text=_decode(rt.tokenizer, _strip_terminal_stop(tokens, stop_token_ids)),
        stats=stats,
        finish_reason=finish_reason,
    )
