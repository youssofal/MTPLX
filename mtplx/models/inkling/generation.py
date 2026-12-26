"""Target-sampled prefix verification. Only committed tokens advance either model's history."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from copy import copy as shallow_copy, deepcopy
import hashlib
import os
import secrets
from time import perf_counter
import mlx.core as mx
import numpy as np

from mtplx.attention_context import attention_phase
from mtplx import copied_rounds
from mtplx.decode_timing import decode_rate
from mtplx.engine import runtime as _native_engine
from mtplx.generation import (
    ClientControlledDraw,
    GenerationFinalState,
    GenerationOutput,
    GenerationStats,
    _commit_ar_prompt_state,
    _default_stop_tokens,
    _eval as settle_owner_work,
    _finish_reason_from_tokens,
    _prefill_chunk_size,
    _sample_from_logits,
    first_token_logprobs,
    restore_or_prefill_prompt_state,
)
from mtplx.engine import buffer_limits as _buffer_limits
from mtplx.one_copy import one_copy_store
from mtplx.progress_heartbeat import tick as _owner_progress_tick
from mtplx.route_tape import RouteTape, counter_deltas
from mtplx.sampling import client_controls
from mtplx.thinking_guard import ThinkingGuard
from .cache import cache_arrays, prompt_rows
from .copy_draft import PromptCopy
from .customer_controls import ProposalSampler, RepetitionOutput
from .dflash2.history import DraftPromptBank, finish_prefill, measure_prefill, prompt_bank, record_prefill
from .dflash2.tree import TreeCalib
from .fast import draft as fast_draft
from .fast import engine_site, nucleus
from .fast.decoder import (
    SHORT_CONV_8ROW_M5_REGRESSION_ROWS,
    fast_enabled,
    inkling_experiment_flags,
    round_commit_enabled,
    short_conv_8row_guard,
    stage_spec,
)
from .fast.step import wide_rows_exact
from .fast.state import MAX_PANEL
from .fast.routes import count
from .fast import round as fast_round
from .fast import round_program
from .fast import shared_round
from .protocol import completion_text
from .runtime import observe_dflash2_prefill
from .sampling import NativeDrawsAhead, draw_native, is_native_sampler
from mtplx.token_ids import JoinedTokens, token_id_bytes
from . import default_draft_depth
from .batch_generation import (
    InklingBatchRequest,
    InklingBatchResult,
    InklingMTPBatchService,
    _BatchSlot,
    _JoinBatch,
    _SOLO_BATCH,
    _yield_inkling_owner,
    batch_dflash2_enabled,
    generate_batch,
)


from collections.abc import Mapping
from mtplx.engine.contracts import (
    compute_native_round_pct as _compute_native_round_pct,
    compute_stage_native_pct as _compute_stage_native_pct,
)

def _snapshot_dflash2_counter_dict(src: Mapping[str, object] | None) -> dict[str, object]:
    if not isinstance(src, Mapping):
        return {}
    out = dict(src)
    decl = src.get("decline_counts")
    out["decline_counts"] = dict(decl) if isinstance(decl, Mapping) else {}
    return out


_DFLASH2_DRAFT_COUNTER_KEYS: tuple[str, ...] = (
    "native_rounds",
    "mlx_rounds",
    "eager_rounds",
)
_DFLASH2_VERIFY_COUNTER_KEYS: tuple[str, ...] = (
    "native_rounds",
    "w1_native_rounds",
    "mlx_replay_rounds",
    "fast_rounds",
    "reference_rounds",
)


def _empty_dflash2_counter_acc() -> dict[str, object]:
    return {
        "native_rounds": 0,
        "mlx_rounds": 0,
        "eager_rounds": 0,
        "w1_native_rounds": 0,
        "mlx_replay_rounds": 0,
        "fast_rounds": 0,
        "reference_rounds": 0,
        "last_route": "",
        "last_decline": None,
        "decline_counts": {},
    }


def _accumulate_dflash2_counter_delta(
    acc: dict[str, object],
    before: Mapping[str, object] | None,
    after: Mapping[str, object] | None,
    *,
    counter_keys: tuple[str, ...],
) -> None:
    b = before if isinstance(before, Mapping) else {}
    a = after if isinstance(after, Mapping) else {}
    step_total = 0
    for key in counter_keys:
        diff = max(0, int(a.get(key) or 0) - int(b.get(key) or 0))
        if diff > 0:
            acc[key] = int(acc.get(key) or 0) + diff
            step_total += diff
    b_dec = b.get("decline_counts") if isinstance(b.get("decline_counts"), Mapping) else {}
    a_dec = a.get("decline_counts") if isinstance(a.get("decline_counts"), Mapping) else {}
    acc_dec = acc.setdefault("decline_counts", {})
    if isinstance(acc_dec, dict):
        for rk, rv in a_dec.items():
            diff = max(0, int(rv or 0) - int(b_dec.get(rk, 0) or 0))
            if diff > 0:
                k = str(rk)
                acc_dec[k] = int(acc_dec.get(k, 0) or 0) + diff
                step_total += diff
    if step_total > 0:
        acc["last_route"] = str(a.get("last_route") or "")
        acc["last_decline"] = a.get("last_decline")


def _dflash2_stage_metrics_from_delta(
    draft_before: Mapping[str, object] | None,
    draft_after: Mapping[str, object] | None,
    verify_before: Mapping[str, object] | None,
    verify_after: Mapping[str, object] | None,
    *,
    fallback_rounds: int = 0,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    """Compute honest per-request Inkling DFlash2 stage native metrics and decline counters."""
    db = draft_before if isinstance(draft_before, Mapping) else {}
    da = draft_after if isinstance(draft_after, Mapping) else {}
    vb = verify_before if isinstance(verify_before, Mapping) else {}
    va = verify_after if isinstance(verify_after, Mapping) else {}

    def _delta(after: Mapping[str, object], before: Mapping[str, object], key: str) -> int:
        return max(0, int(after.get(key) or 0) - int(before.get(key) or 0))

    draft_native = _delta(da, db, "native_rounds")
    draft_mlx = _delta(da, db, "mlx_rounds")
    draft_eager = _delta(da, db, "eager_rounds")
    draft_total = draft_native + draft_mlx + draft_eager

    verify_dflash_native = _delta(va, vb, "native_rounds")
    verify_w1_native = _delta(va, vb, "w1_native_rounds")
    verify_native = verify_dflash_native + verify_w1_native
    verify_mlx = _delta(va, vb, "mlx_replay_rounds")
    verify_fast = _delta(va, vb, "fast_rounds")
    verify_ref = _delta(va, vb, "reference_rounds")
    verify_total = verify_native + verify_mlx + verify_fast + verify_ref
    if verify_total == 0 and int(fallback_rounds) > 0:
        verify_total = int(fallback_rounds)

    declines: dict[str, int] = {}

    def _merge_decline_delta(
        after: Mapping[str, object],
        before: Mapping[str, object],
        non_native_total: int,
        fallback_key: str,
    ) -> None:
        a_dec = after.get("decline_counts") if isinstance(after.get("decline_counts"), Mapping) else {}
        b_dec = before.get("decline_counts") if isinstance(before.get("decline_counts"), Mapping) else {}
        attributed = 0
        for rk, rv in a_dec.items():
            diff = max(0, int(rv or 0) - int(b_dec.get(rk, 0) or 0))
            if diff > 0:
                key = str(rk)
                declines[key] = declines.get(key, 0) + diff
                attributed += diff
        rem = non_native_total - attributed
        if rem > 0:
            declines[fallback_key] = declines.get(fallback_key, 0) + rem

    _merge_decline_delta(da, db, draft_mlx + draft_eager, "dflash2_draft_non_native")
    _merge_decline_delta(
        va, vb, verify_mlx + verify_fast + verify_ref, "dflash2_verify_non_native"
    )
    declines = dict(sorted(declines.items()))
    top_decline = max(declines, key=lambda k: declines[k]) if declines else None

    raw_draft_pct = _compute_stage_native_pct(draft_native, draft_total)
    raw_verify_pct = _compute_stage_native_pct(verify_native, verify_total)
    raw_overall_pct = _compute_native_round_pct(
        draft_native_rounds=draft_native,
        draft_total_rounds=draft_total,
        verify_native_rounds=verify_native,
        verify_total_rounds=verify_total,
        require_draft=True,
    )
    draft_pct = round(raw_draft_pct, 4) if raw_draft_pct is not None else None
    verify_pct = round(raw_verify_pct, 4) if raw_verify_pct is not None else None
    overall_pct = round(raw_overall_pct, 4) if raw_overall_pct is not None else None

    native_rounds = (
        min(draft_native, verify_native)
        if (draft_total > 0 and verify_total > 0)
        else 0
    )
    stage_kwargs: dict[str, object] = {
        "executed_speculation_mode": "block-drafter",
        "total_rounds": verify_total,
        "native_rounds": native_rounds,
        "native_round_pct": overall_pct,
        "draft_native_rounds": draft_native,
        "draft_total_rounds": draft_total,
        "draft_native_pct": draft_pct,
        "verify_native_rounds": verify_native,
        "verify_total_rounds": verify_total,
        "verify_native_pct": verify_pct,
        "decline_counters": declines,
        "round_decline_counters": dict(declines),
        "top_decline_reason": top_decline,
        "v3_runtime_receipt": {
            "executed_speculation_mode": "block-drafter",
            "draft_native_rounds": draft_native,
            "draft_total_rounds": draft_total,
            "draft_native_pct": draft_pct,
            "verify_native_rounds": verify_native,
            "verify_total_rounds": verify_total,
            "verify_native_pct": verify_pct,
            "native_round_pct": overall_pct,
            "decline_counters": dict(declines),
            "top_decline_reason": top_decline,
        },
    }
    draft_replay_delta: dict[str, object] = {
        "native_rounds": draft_native,
        "mlx_rounds": draft_mlx,
        "eager_rounds": draft_eager,
        "total_rounds": draft_total,
        "last_route": str(da.get("last_route") or ""),
        "last_decline": da.get("last_decline"),
    }
    fast_verify_delta: dict[str, object] = {
        "native_rounds": verify_dflash_native,
        "w1_native_rounds": verify_w1_native,
        "mlx_replay_rounds": verify_mlx,
        "fast_rounds": verify_fast,
        "reference_rounds": verify_ref,
        "total_rounds": verify_total,
        "last_route": str(va.get("last_route") or ""),
        "last_decline": va.get("last_decline"),
    }
    return stage_kwargs, draft_replay_delta, fast_verify_delta


def served_proposals(device_ok, draft_temperature, proposals, dspark_tokens, *, draft_config=None):
    """The proposal method, temperature and sampled count of the route that served them."""
    if not device_ok:
        return {"proposal_route": "host_" + ("sampled" if proposals.sampled else "argmax")}
    sampled = draft_temperature > 0
    result = {"proposal_route": "device_" + ("sampled" if sampled else "argmax"),
              "method": "sampled" if sampled else "argmax", "temperature": draft_temperature,
              "sampled_tokens": dspark_tokens if sampled else 0}
    if sampled and draft_config is not None:
        # The host's implicit argmax reports k=1. The device actually drew
        # from this configured proposal law, including a mirrored target cut.
        result.update(top_p=float(draft_config.top_p), top_k=int(draft_config.top_k or 0))
    return result


def decision_route(sampler, *, constraint=None, draft_sampler=None, verify_strategy=None):
    """``(True, None)`` when the GPU decides the rounds and draws the first token, else
    ``(False, reason)`` for the host decision (RC6's draws), which every request can take.

    Client controls (logit_bias, min_p, repetition_penalty) ride the device round: they are
    applied to the rows it decides from (``ClientControlledDraw.rows``), so the ratio rule and
    the drafter's sampled proposals serve those requests too."""
    if not fast_enabled():
        # MTPLX_INKLING_FAST=off restores RC6's whole path: its forward and its host decision.
        return False, "fast_path_off"
    if verify_strategy == "target_prefix":
        return False, "target_prefix"
    return fast_round.supported(sampler, constraint=constraint, draft_sampler=draft_sampler)


V3_GRAMMAR_ENV = "MTPLX_INKLING_V3_GRAMMAR"
_V3_TOGGLE_ENVS = {
    "bfloat_mma": "MTPLX_INKLING_EXP_BFLOAT_MMA",
    "cached_residual_mix": "MTPLX_INKLING_EXP_CACHED_RESIDUAL_MIX",
    "exp_21row_attend": "MTPLX_INKLING_EXP_21ROW_ATTEND",
    "exp_draft_ring_split_wrap": "MTPLX_INKLING_EXP_DRAFT_RING_SPLIT_WRAP",
}
_V3_TOGGLE_ALIAS_ENVS = {
    "bfloat_mma": "MTPLX_INKLING_BFLOAT_MMA",
    "cached_residual_mix": "MTPLX_INKLING_CACHED_RESIDUAL_MIX",
}
_PROMPT_SHORT_CONV_ENV = "MTPLX_INKLING_PROMPT_SHORT_CONV"


def v3_grammar_enabled() -> bool:
    """Whether Inkling constrained requests route through C++ packed bitmask + V3 GPU verifier.

    ON by default; ``MTPLX_INKLING_V3_GRAMMAR=0`` restores the per-row host fallback for A/B.
    """
    return os.environ.get(V3_GRAMMAR_ENV, "1").strip().lower() not in ("0", "off", "false", "no", "")


def v3_toggle_state() -> dict:
    """Live snapshot of Inkling V3 toggleable wins, native engine state, and M5 guards."""
    flags = inkling_experiment_flags()
    engine_state = _native_engine.status_summary()
    return {
        **flags,
        "bfloat_mma": bool(flags.get("exp_bfloat_mma", False)),
        "cached_residual_mix": bool(flags.get("exp_cached_residual_mix", False)),
        "v3_grammar_enabled": v3_grammar_enabled(),
        "native_engine_active": bool(engine_state.get("native_engine_active", False)),
        "native_engine_version": engine_state.get("native_engine_version"),
    }


@contextmanager
def v3_toggles(
    *,
    bfloat_mma: bool | None = None,
    cached_residual_mix: bool | None = None,
    exp_21row_attend: bool | None = None,
    exp_draft_ring_split_wrap: bool | None = None,
    guard_short_conv_8row_m5: bool = True,
):
    """Scoped context cleanly exposing W2-4 Inkling toggleable wins and M5 regression guards.

    Any toggle left as ``None`` keeps the process environment untouched (preserving W8 B1
    bit-parity by default). Also enforces ``short_conv_8row_guard(8)`` on M5 hardware so
    W8's documented 8-row short-conv M5 regression stays blocked unless explicitly overridden.
    """
    overrides = _resolve_stream_v3_env_overrides(
        bfloat_mma=bfloat_mma,
        cached_residual_mix=cached_residual_mix,
        exp_21row_attend=exp_21row_attend,
        exp_draft_ring_split_wrap=exp_draft_ring_split_wrap,
        guard_short_conv_8row_m5=guard_short_conv_8row_m5,
    )
    with _scoped_env_overrides(overrides):
        yield v3_toggle_state()


def _resolve_stream_v3_env_overrides(
    *,
    guard_short_conv_8row_m5: bool = True,
    **toggles: bool | None,
) -> dict[str, str]:
    """Compute per-stream process-env overrides without holding them open across yields."""
    overrides = {_V3_TOGGLE_ENVS[k]: "1" if v else "0" for k, v in toggles.items() if v is not None}
    if guard_short_conv_8row_m5:
        allowed, _reason = short_conv_8row_guard(
            SHORT_CONV_8ROW_M5_REGRESSION_ROWS, record=True
        )
        if not allowed:
            raw_sc = os.environ.get(_PROMPT_SHORT_CONV_ENV, "").strip().lower()
            if raw_sc in ("1", "on", "true", "yes"):
                overrides[_PROMPT_SHORT_CONV_ENV] = "0"
    return overrides


@contextmanager
def _scoped_env_overrides(overrides: Mapping[str, str] | None):
    """Temporarily apply ``overrides`` to ``os.environ`` and always restore prior values."""
    if not overrides:
        yield
        return
    saved: dict[str, str | None] = {}
    try:
        for env_name, value in overrides.items():
            saved[env_name] = os.environ.get(env_name)
            os.environ[env_name] = value
        yield
    finally:
        for env_name, prior in saved.items():
            if prior is None:
                os.environ.pop(env_name, None)
            else:
                os.environ[env_name] = prior


def _is_llguidance_constraint(constraint) -> bool:
    """True when ``constraint`` is a real llguidance-backed ``GrammarConstraint``."""
    return bool(
        constraint is not None
        and callable(getattr(constraint, "_bind", None))
        and callable(getattr(constraint, "_check_matcher_error", None))
        and callable(getattr(constraint, "advance", None))
        and callable(getattr(constraint, "mask_window_logits", None))
    )


def v3_grammar_route(sampler, *, constraint=None, draft_sampler=None, verify_strategy=None):
    """``(True, None)`` when a constrained request can run single-pass C++ bitmask + V3 GPU
    speculative verification instead of the per-row host ``mask_logits_row`` fallback."""
    if constraint is None:
        return False, "no_constraint"
    if not v3_grammar_enabled():
        return False, "v3_grammar_off"
    if not fast_enabled():
        return False, "fast_path_off"
    if verify_strategy == "target_prefix":
        return False, "target_prefix"
    if draft_sampler is not None and float(getattr(draft_sampler, "temperature", 0.0) or 0.0) > 0.0:
        return False, "sampled_draft_unsupported"
    if not _is_llguidance_constraint(constraint):
        return False, "grammar_custom_py_hook"
    return True, None


def _build_llguidance_bitmask_rows(
    constraint, drafts: list[int], vocab_size: int, *, return_numpy: bool = False
) -> mx.array | tuple[mx.array, np.ndarray] | None:
    """Compute all ``len(drafts) + 1`` packed uint32 grammar rows in ONE C++ llguidance call."""
    import llguidance.mlx as _llg_mlx

    if constraint._matcher is None:
        constraint._bind(int(vocab_size))
    if constraint._matcher.is_stopped():
        constraint._check_matcher_error()
        return None
    started = perf_counter()
    draft_ids = [int(t) for t in drafts]
    bitmask = _llg_mlx.allocate_token_bitmask(len(draft_ids) + 1, int(vocab_size))
    constraint._matcher.unsafe_compute_mask_ptr_with_draft_token(
        bitmask.ctypes.data,
        bitmask.shape[1] * bitmask.itemsize,
        draft_ids,
    )
    constraint._check_matcher_error()
    constraint.mask_time_s = float(getattr(constraint, "mask_time_s", 0.0)) + (perf_counter() - started)
    constraint.masked_steps = int(getattr(constraint, "masked_steps", 0)) + len(draft_ids) + 1
    packed_u32 = np.ascontiguousarray(bitmask.view(np.uint32))
    bm_mx = mx.array(packed_u32, dtype=mx.uint32)
    if return_numpy:
        return bm_mx, packed_u32
    return bm_mx


def _verify_round_with_v3_spec_verifier(
    *,
    rt,
    rows: mx.array,
    anchor: int,
    guesses: list[int],
    position: int,
    seed: int,
    sampler,
    constraint,
    counts: Counter,
    seen_tokens: list[int],
    stop,
    max_tokens_total: int,
    emitted_so_far: int,
    copied_round: bool,
    commit_epoch: int,
):
    """Run V3 GPU speculative verification with optional single-pass C++ grammar bitmask."""
    from mtplx.engine.contracts import ProposalSource, RngCounter, RoundSlotInput
    from mtplx.engine.v3_verifier import SpeculativeTree, V3SpeculativeVerifier

    vocab = int(rows.shape[-1])
    bm_rows: mx.array | None = None
    bm_np: np.ndarray | None = None
    if constraint is not None:
        built = _build_llguidance_bitmask_rows(constraint, guesses, vocab, return_numpy=True)
        if built is not None:
            bm_rows, bm_np = built
    builder = getattr(rt, "v3_round_builder", None)
    if bm_np is not None and builder is not None and hasattr(builder, "set_grammar_row_masks"):
        try:
            builder.set_grammar_row_masks(bm_np.tolist())
            count("decision.v3_grammar_builder_synced")
        except Exception as exc:
            count(f"decision.v3_grammar_builder_sync_err.{type(exc).__name__}")
    proposal_source = ProposalSource.LOOKUP_COPY if copied_round else ProposalSource.MTP_CHAIN
    tree = SpeculativeTree.from_chain(
        int(anchor),
        [int(t) for t in guesses],
        proposal_source=proposal_source,
        is_copy=True,
        selected_before_draw=True,
        temperature=0.0,
    )
    width = len(guesses) + 1
    words_per_row = int(bm_np.shape[1]) if bm_np is not None and bm_np.ndim == 2 else 0
    slot_input = RoundSlotInput(
        slot_id=0,
        generation=int(commit_epoch),
        committed_base_offset=int(position),
        offset=int(position),
        width=width,
        kept_count=width,
        grammar_mask_stride=words_per_row,
        grammar_vocab_words=words_per_row,
        rng=RngCounter(seed=int(seed), position=int(position), draw=0),
        max_output_tokens=int(max_tokens_total),
        emitted_tokens=int(emitted_so_far),
        sampled=bool(float(getattr(sampler, "temperature", 0.0) or 0.0) > 0.0),
        has_grammar=bool(bm_rows is not None),
        lookup_copy_active=bool(copied_round),
    )
    verifier = getattr(rt, "_v3_spec_verifier", None)
    if verifier is None:
        verifier = V3SpeculativeVerifier()
        try:
            setattr(rt, "_v3_spec_verifier", verifier)
        except Exception:
            pass
    return verifier.verify_tree(
        tree,
        rows,
        slot_input,
        sampler,
        grammar_bitmask=bm_rows,
        seen_token_ids=seen_tokens,
        completion_token_counts=counts,
        stop_token_ids=frozenset(int(t) for t in stop),
        commit_epoch=int(commit_epoch),
    )


def checked_device_draw(row_logits, *, position, seed, temperature, controls=None, filters=None):
    """The GPU's draw of one token from a logits row, refused like every host draw when the row
    has NaN, or no finite maximum (+inf, or every entry -inf): one read gives the token and the
    row's status, and a bad row raises the existing numerical error before the id is counted,
    streamed, embedded or banked (review 1, finding 3). ``controls`` (the request's
    ``ClientControlledDraw``) shapes the row first; the error's census reads the model's row."""
    row = row_logits.reshape(1, -1)
    law = controls.rows(row, defer_min_p=filters is not None) if controls is not None else row
    drawn = fast_round.draw_checked(law, position=position, seed=seed, temperature=temperature, filters=filters)
    try:
        return fast_round.read_draw(drawn, rows=row, settle=settle_owner_work)[0], True
    except nucleus.FilterRefused as refusal:
        count(f"draw.host.{refusal.reason}")
        return None, False


class Boundary:
    """What the body yields between two rounds (a driver may run other streams' rounds before it resumes):
    live references to the stream's generated tokens and its cache, for the driver to read, never write."""

    __slots__ = ("tokens", "cache", "prompt_tokens")

    def __init__(self, tokens, cache, prompt_tokens):
        self.tokens, self.cache, self.prompt_tokens = tokens, cache, prompt_tokens


class RoundRequest:
    """A round the body asks its driver to serve: ``round_program.serve`` with these arguments. Alone
    (``run_alone``) the driver serves it at once, exactly as the body used to call it; a driver of several
    streams (``streams.run_round``) may serve the requests of every stream at the boundary in one shared
    round, each stream getting the ``Round`` its solo call would have returned."""

    __slots__ = ("rt", "anchor", "cache", "proposals", "position", "seed", "temperature", "draft_temperature",
                 "commit", "stops", "remaining", "flexible", "rate", "asked",
                 "filters", "draft_filters", "rewind_possible", "_env_overrides")

    def __init__(self, rt, anchor, cache, proposals, *, position, seed, temperature, draft_temperature, commit,
                 stops, remaining, flexible=False, rate=None, filters=None, draft_filters=None,
                 rewind_possible=True, env_overrides=None):
        self.rt, self.anchor, self.cache, self.proposals = rt, anchor, cache, proposals
        self.position, self.seed = position, seed
        self.temperature, self.draft_temperature = temperature, draft_temperature
        self.commit, self.stops, self.remaining = commit, stops, remaining
        # ``flexible``: the stream's tokens do not depend on its proposal count (a greedy target: every token is
        # the target's argmax after the committed history, and every verify row is the one-row step's), so a
        # driver of several streams may serve this round with fewer proposals, down to none (a plain step).
        # ``rate`` is the stream's measured acceptance (its depth controller's), ``asked`` its own choice.
        self.flexible, self.rate, self.asked = flexible, rate, proposals
        self.filters, self.draft_filters, self.rewind_possible = filters, draft_filters, bool(rewind_possible)
        self._env_overrides = env_overrides

    def serve(self):
        with _scoped_env_overrides(self._env_overrides), attention_phase("decode_verify"):
            return round_program.serve(
                self.rt, self.anchor, self.cache, self.proposals, position=self.position,
                seed=self.seed, temperature=self.temperature,
                draft_temperature=self.draft_temperature,
                filters=self.filters, draft_filters=self.draft_filters,
                **(
                    {"stops": self.stops, "remaining": self.remaining, "rewind_possible": self.rewind_possible}
                    if self.commit
                    else {}
                ),
            )


class VerifyRequest:
    """A verify the body asks its driver to serve: ``rt.verify(block, cache)`` for a copy-lane round (its proposals
    are the prompt's own tokens, so there is no drafter and no decision to share). Alone (``run_alone``) the driver
    serves it at once, exactly as the body used to call it; a driver of several streams may verify its block inside
    a shared step beside the other streams' rows, the stream getting the ``(rows, features, pending)`` its own verify
    would have returned (the body then decides and commits the round as it always does)."""

    __slots__ = ("rt", "block", "cache", "proposals", "asked", "flexible", "rate", "commit", "_env_overrides")

    def __init__(self, rt, block, cache, *, env_overrides=None):
        self.rt, self.block, self.cache = rt, block, cache
        self.proposals = self.asked = len(block) - 1
        self.flexible, self.rate, self.commit = False, None, False
        self._env_overrides = env_overrides

    def serve(self):
        with _scoped_env_overrides(self._env_overrides), attention_phase("decode_verify"):
            return self.rt.verify(self.block, self.cache)


class CommitRequest:
    """A commit the body asks its driver to serve, for a round whose verify ran inside a shared step (its pending
    carries ``panel``): ``rt.commit(cache, features, pending, kept, total)``. Alone the driver serves it at once,
    exactly as the body used to call it; a driver of several streams may write every such stream's rows together
    (``fast.shared_commit``: each visit's kept rows of up to 8 streams in one launch, the same bytes), then runs
    each stream's ``finish`` in that stream's own context (its counters, its drafter's observe)."""

    __slots__ = ("rt", "cache", "features", "pending", "kept", "total", "proposals", "asked", "flexible", "rate",
                 "commit", "_env_overrides")

    def __init__(self, rt, cache, features, pending, kept, total, *, env_overrides=None):
        self.rt, self.cache, self.features, self.pending = rt, cache, features, pending
        self.kept, self.total = kept, total
        # No verify rows: the drivers' row counts (proposals + 1) add nothing for it.
        self.proposals = self.asked = -1
        self.flexible, self.rate, self.commit = False, None, False
        self._env_overrides = env_overrides

    def serve(self):
        with _scoped_env_overrides(self._env_overrides), attention_phase("decode_verify"):
            return self.rt.commit(self.cache, self.features, self.pending, self.kept, self.total)

    def finish(self):
        """What ``FastDecoder.commit`` does after the trunk's writes, once the driver wrote them."""
        with _scoped_env_overrides(self._env_overrides), attention_phase("decode_verify"):
            return self.rt.fast.finish_commit(self.cache, self.features, self.pending, self.kept)


def shared_commit_enabled():
    """Whether a round verified inside a shared step asks its driver to commit it (``CommitRequest``), so a driver
    of several streams can write their rows together. On unless ``MTPLX_INKLING_SHARED_COMMIT=0``; alone it is the
    same call."""
    return os.environ.get("MTPLX_INKLING_SHARED_COMMIT", "on").strip().lower() not in ("0", "off", "false", "no")


#: What a body may ask its driver to serve between two boundaries.
PROGRAM_REQUESTS = (RoundRequest, VerifyRequest, CommitRequest)


#: Whether the stream's driver advances other live streams around this one's rounds (``streams.run_round`` sets it in
#: each stream's own context every call). A round's wall time in company carries the other streams' turns or rows,
#: so it prices no depth of this stream (``DepthTableCheck`` reads rounds alone only).
_IN_COMPANY: ContextVar = ContextVar("inkling_round_in_company", default=False)


def set_round_company(value):
    _IN_COMPANY.set(bool(value))


def round_in_company():
    return _IN_COMPANY.get()


#: Request-scoped on-transition hook reporting the observed Inkling decode route
#: (``"block-drafter"``, ``"mtp"``, or ``"off"``) to the server's in-flight handle.
_SPECULATION_HOOK: ContextVar = ContextVar("inkling_speculation_hook", default=None)


@contextmanager
def speculation_mode_hook(callback):
    token = _SPECULATION_HOOK.set(callback)
    try:
        yield
    finally:
        _SPECULATION_HOOK.reset(token)


def copy_rounds_shared():
    """Whether a copy-lane round's verify is asked of the driver (``VerifyRequest``: it may ride a shared step in
    company) rather than run inline. On unless ``MTPLX_INKLING_SHARED_COPY=0``; alone it is the same call."""
    return os.environ.get("MTPLX_INKLING_SHARED_COPY", "on").strip().lower() not in ("0", "off", "false", "no")


def flexible_kind_of(target_temperature, auto_depth, seed_explicit):
    """Which rounds a driver of several streams may cut to fewer proposals (``RoundRequest.flexible``): a greedy
    target's, "greedy" (its tokens are the argmax chain after its committed history whatever the count: class A),
    and behind ``MTPLX_INKLING_PLAIN_UNSEEDED=1`` a sampled target's whose seed the server drew, "unseeded" (the same
    output law, other tokens: class B). None for an explicit depth (always kept) and for every other request."""
    if not auto_depth:
        return None
    if not target_temperature or target_temperature <= 0:
        return "greedy"
    if not seed_explicit and shared_round.unseeded_flexible_enabled():
        return "unseeded"
    return None


def run_alone(body):
    """Drive one ``stream_body`` to its end, serving each round it asks for at once (one request alone).
    A round that raises raises inside the body, where it asked for it, as when the body called it."""
    reply, error = None, None
    while True:
        try:
            message = body.throw(error) if error is not None else body.send(reply)
        except StopIteration as done:
            return done.value
        reply, error = None, None
        if isinstance(message, PROGRAM_REQUESTS):
            try:
                reply = message.serve()
            except BaseException as exc:  # noqa: BLE001 - handed back to the body, which raises it
                error = exc


def generate(
    rt,
    prompt_ids,
    *,
    max_tokens,
    sampler,
    depth,
    seed,
    stop_token_ids,
    token_callback,
    prefill_callback,
    session_bank,
    session_id,
    session_restore_mode,
    session_template_hash,
    session_draft_head_identity,
    session_policy_fingerprint,
    capture_final_state,
    commit_prompt_state_to_bank,
    vision_splice,
    constraint,
    abort_check,
    first_token_logprobs_top_k,
    store_prefix_snapshot,
    draft_sampler=None,
    repetition_stop=False,
    verify_strategy=None,
    thinking_guard=None,
    seed_explicit=True,
    bfloat_mma=None,
    cached_residual_mix=None,
    v3_spec_verify=None,
    warmup=False,
):
    """One request alone: ``stream_body``'s rounds back to back, every program round served as it asks."""
    return run_alone(stream_body(
        rt, prompt_ids, max_tokens=max_tokens, sampler=sampler, depth=depth, seed=seed,
        stop_token_ids=stop_token_ids, token_callback=token_callback, prefill_callback=prefill_callback,
        session_bank=session_bank, session_id=session_id, session_restore_mode=session_restore_mode,
        session_template_hash=session_template_hash, session_draft_head_identity=session_draft_head_identity,
        session_policy_fingerprint=session_policy_fingerprint, capture_final_state=capture_final_state,
        commit_prompt_state_to_bank=commit_prompt_state_to_bank, vision_splice=vision_splice,
        constraint=constraint, abort_check=abort_check, first_token_logprobs_top_k=first_token_logprobs_top_k,
        store_prefix_snapshot=store_prefix_snapshot, draft_sampler=draft_sampler,
        repetition_stop=repetition_stop, verify_strategy=verify_strategy,
        thinking_guard=thinking_guard, seed_explicit=seed_explicit,
        bfloat_mma=bfloat_mma, cached_residual_mix=cached_residual_mix,
        v3_spec_verify=v3_spec_verify, warmup=warmup,
    ))


def stream_body(
    rt,
    prompt_ids,
    *,
    max_tokens,
    sampler,
    depth,
    seed,
    stop_token_ids,
    token_callback,
    prefill_callback,
    session_bank,
    session_id,
    session_restore_mode,
    session_template_hash,
    session_draft_head_identity,
    session_policy_fingerprint,
    capture_final_state,
    commit_prompt_state_to_bank,
    vision_splice,
    constraint,
    abort_check,
    first_token_logprobs_top_k,
    store_prefix_snapshot,
    draft_sampler=None,
    repetition_stop=False,
    verify_strategy=None,
    thinking_guard=None,
    seed_explicit=True,
    bfloat_mma=None,
    cached_residual_mix=None,
    v3_spec_verify=None,
    warmup=False,
):
    """One request's loop as a resumable body (see ``Boundary``, ``RoundRequest``, ``run_alone``).

    ``seed_explicit``: the client (or the operator) chose the seed. False only when the server drew it itself:
    then no solo run exists that anyone could compare with, and with ``MTPLX_INKLING_PLAIN_UNSEEDED=1`` a sampled
    round in company may take fewer proposals than its own choice (same output law, other tokens: class B).
    ``bfloat_mma`` / ``cached_residual_mix`` expose W2-4 proven toggleable wins without altering W8 B1
    defaults when left as ``None``."""
    overrides = _resolve_stream_v3_env_overrides(
        bfloat_mma=bfloat_mma,
        cached_residual_mix=cached_residual_mix,
    )
    body = _stream_body(
        rt,
        prompt_ids,
        max_tokens=max_tokens,
        sampler=sampler,
        depth=depth,
        seed=seed,
        stop_token_ids=stop_token_ids,
        token_callback=token_callback,
        prefill_callback=prefill_callback,
        session_bank=session_bank,
        session_id=session_id,
        session_restore_mode=session_restore_mode,
        session_template_hash=session_template_hash,
        session_draft_head_identity=session_draft_head_identity,
        session_policy_fingerprint=session_policy_fingerprint,
        capture_final_state=capture_final_state,
        commit_prompt_state_to_bank=commit_prompt_state_to_bank,
        vision_splice=vision_splice,
        constraint=constraint,
        abort_check=abort_check,
        first_token_logprobs_top_k=first_token_logprobs_top_k,
        store_prefix_snapshot=store_prefix_snapshot,
        draft_sampler=draft_sampler,
        repetition_stop=repetition_stop,
        verify_strategy=verify_strategy,
        thinking_guard=thinking_guard,
        seed_explicit=seed_explicit,
        v3_spec_verify=v3_spec_verify,
        warmup=warmup,
        _env_overrides=overrides or None,
    )
    if not overrides:
        return (yield from body)
    reply, error = None, None
    closed = False
    try:
        while True:
            with _scoped_env_overrides(overrides):
                try:
                    message = body.throw(error) if error is not None else body.send(reply)
                except StopIteration as done:
                    closed = True
                    return done.value
                except BaseException:
                    closed = True
                    raise
            reply, error = None, None
            try:
                reply = yield message
            except GeneratorExit:
                raise
            except BaseException as exc:
                error = exc
    finally:
        if not closed:
            with _scoped_env_overrides(overrides):
                body.close()


def _stream_body(
    rt,
    prompt_ids,
    *,
    max_tokens,
    sampler,
    depth,
    seed,
    stop_token_ids,
    token_callback,
    prefill_callback,
    session_bank,
    session_id,
    session_restore_mode,
    session_template_hash,
    session_draft_head_identity,
    session_policy_fingerprint,
    capture_final_state,
    commit_prompt_state_to_bank,
    vision_splice,
    constraint,
    abort_check,
    first_token_logprobs_top_k,
    store_prefix_snapshot,
    draft_sampler=None,
    repetition_stop=False,
    verify_strategy=None,
    thinking_guard=None,
    seed_explicit=True,
    v3_spec_verify=None,
    warmup=False,
    _env_overrides=None,
):
    dflash2 = getattr(rt, "dflash2", None)
    if rt.drafter is None and dflash2 is None:
        raise RuntimeError("DSpark requires the Inkling draft weights")
    if rt.drafter is not None:
        if depth is None:
            depth = default_draft_depth()
        if depth is not None and not 1 <= depth < rt.drafter.width:
            raise ValueError(f"DSpark depth must be between 1 and {rt.drafter.width - 1}")
    # logit_bias / repetition_penalty / min_p on every row the request draws from: the device
    # round's rows before its decision (ClientControlledDraw.rows) and the host draw's alike;
    # every emitted token is observed for the repetition penalty, whichever route drew it.
    controls = ClientControlledDraw(sampler, prompt_ids) if client_controls(sampler) else None
    has_count_penalties = bool(
        float(getattr(sampler, "presence_penalty", 0.0) or 0.0) != 0.0
        or float(getattr(sampler, "frequency_penalty", 0.0) or 0.0) != 0.0
    )
    dflash2_env_off = (
        os.environ.get("MTPLX_INKLING_DFLASH2", "").strip().lower()
        in ("0", "off", "false", "no")
    )
    dflash2_eligible = bool(
        dflash2 is not None
        and not dflash2_env_off
        and constraint is None
        and verify_strategy != "target_prefix"
        and draft_sampler is None
        and not has_count_penalties
        and (controls is None or controls.names == ("min_p",))
    )
    if rt.drafter is None and not dflash2_eligible:
        raise RuntimeError("Requested decoding options require bundled Inkling draft weights")
    if warmup and dflash2_eligible:
        # Warm the real drafter and reuse measured costs, but keep synthetic
        # acceptance, width history and stall backoff local to this warmup.
        dflash2 = shallow_copy(dflash2)
        dflash2.calib = deepcopy(dflash2.calib)
        dflash2.budget = shallow_copy(dflash2.budget)
        dflash2.budget.choices = []
    dflash_ctx = dflash2.make_context() if dflash2_eligible else None
    history = {}
    session_bank = prompt_bank(rt, session_bank, dflash_ctx, len(prompt_ids), history)
    start = perf_counter()
    # Keep MLX's own command-buffer size limit throughout prefill (and chunk evals) so long-prompt
    # peak RAM never grows; decode_enter() lifts it only once decode actually starts below.
    _buffer_limits.prefill_enter()
    try:
        # The read's global banks are allocated once, at the prompt's rows (cache.size_global_banks).
        prefill_obs = observe_dflash2_prefill(dflash_ctx) if dflash_ctx is not None else nullcontext()
        with (prompt_rows(len(prompt_ids)), prefill_obs,
              measure_prefill(dflash_ctx, prefill_callback) as (progress, prefill_steps)):
            prompt = restore_or_prefill_prompt_state(
                rt,
                prompt_ids,
                mtp_history_policy="cycle",
                session_bank=session_bank,
                session_id=session_id,
                restore_mode=session_restore_mode,
                template_hash=session_template_hash,
                draft_head_identity=session_draft_head_identity,
                policy_fingerprint=session_policy_fingerprint,
                prefill_callback=progress,
                capture_hidden=(session_bank is not None or dflash2_eligible),
                store_prefix_snapshot=store_prefix_snapshot,
                vision_splice=vision_splice,
                abort_check=abort_check,
            )
    finally:
        _buffer_limits.prefill_exit()
    cache, logits, hidden = prompt.trunk_cache, prompt.logits, prompt.hidden
    rng = np.random.default_rng(seed)
    native_draw = (os.environ.get("MTPLX_INKLING_NATIVE_DRAW", "candidate") == "candidate"
                   and is_native_sampler(sampler) and controls is None)
    # The round is decided on the GPU by the product's ratio law (class B) unless the request
    # asks for the seed-match rule (verify strategy target_prefix: RC6's host FP64 draw) or
    # its sampling law needs the host (grammar, penalties): one small read a round.
    device_ok, device_decline = decision_route(sampler, constraint=constraint, draft_sampler=draft_sampler,
                                               verify_strategy=verify_strategy)
    v3_grammar_ok, v3_grammar_decline = v3_grammar_route(
        sampler,
        constraint=constraint,
        draft_sampler=draft_sampler,
        verify_strategy=verify_strategy,
    )
    count("decision.device" if device_ok else f"decision.host.{device_decline}")
    if device_ok and controls is not None:
        count("decision.device.client_controls")
    if v3_grammar_ok:
        count("decision.v3_grammar_admitted")
    elif constraint is not None and v3_grammar_decline is not None:
        count(f"decision.v3_grammar_decline.{v3_grammar_decline}")
    # MTPLX_INKLING_ROUND_PROGRAM=0 keeps every round on the replayed step and the pieces around
    # it (a diagnostic rollback; round.decline.* counts every round the program does not serve).
    round_program_on = os.environ.get("MTPLX_INKLING_ROUND_PROGRAM", "on").strip().lower() not in (
        "0", "off", "false", "no")
    # The committing round (lane L7): the program also walks its packet with the request's stop
    # ids and remaining budget and writes the kept rows itself, so the host commits nothing.
    # MTPLX_INKLING_ROUND_COMMIT=0 keeps the deciding round and the stock commit (diagnostic).
    round_commit_on = round_commit_enabled()
    # Copy rounds of 9 to 32 rows decided on the GPU by the point-mass law the 2- to 8-row copy
    # rounds use, instead of the host's seed-match draw (default on for unfiltered and filtered
    # requests alike; explicit MTPLX_INKLING_WIDE_DECISION=0 opts out uniformly).
    wide_decision = fast_round.wide_decision_enabled()
    round_seed = int(seed) if seed is not None else secrets.randbits(64)
    target_temperature = float(sampler.temperature or 0.0)
    draft_temperature = float(draft_sampler.temperature) if draft_sampler is not None else target_temperature
    filters = nucleus.request_words(sampler) if device_ok else None
    draft_config = draft_sampler if draft_sampler is not None else sampler
    draft_filters = (nucleus.request_words(draft_config, min_p=draft_config.min_p or sampler.min_p)
                     if device_ok else None)
    # A filtered law includes its min-p floor. Bias, repetition history and
    # standalone floors still need the shaped rows of the piecewise round.
    inline_floor = (controls is not None and controls.names == ("min_p",) and filters is not None
                    and (draft_filters is not None or draft_temperature <= 0))
    program_decline = "client_controls" if controls is not None and not inline_floor else None
    device_rounds = device_fallback_rounds = host_rounds = 0
    v3_grammar_rounds = v3_verifier_rounds = 0
    stop = (
        _default_stop_tokens(rt.tokenizer) if stop_token_ids is None else stop_token_ids
    )
    tokens, counts = [], Counter()
    guard = (
        ThinkingGuard(thinking_guard)
        if thinking_guard is not None and getattr(thinking_guard, "enabled", False)
        else None
    )
    guard_close_index = None
    if guard is not None and guard.config.think_close_token is not None:
        try:
            guard_close_index = guard.config.forced_close_ids.index(
                int(guard.config.think_close_token)
            )
        except ValueError:
            guard_close_index = None
    proposals = ProposalSampler(draft_sampler, seed)
    repetition = (
        RepetitionOutput(token_callback, stop) if repetition_stop and constraint is None else None
    )
    accepted = drafted = rounds = rejects = 0
    device_proposal_rounds = fused_rounds = 0
    draft_s = verify_s = verify_forward_s = 0.0
    tree_widths = []
    copy_spliced_rounds = 0
    dflash2_metal = bool(mx.default_device() == mx.gpu and mx.metal.is_available())
    first_logprobs = None

    def guard_overlay(working):
        if guard is None or not guard.steering_active:
            return None
        if (
            constraint is not None
            and guard.engaged is not None
            and not guard.forced_done
            and not guard._state.in_think
            and guard_close_index is not None
        ):
            # Thinking already closed early (e.g. a grammar prelude cap fired
            # mid-bridge); never boost pre-close bridge tokens into the answer.
            index = len(working) - int(guard.engaged_at or 0)
            if 0 <= index <= guard_close_index:
                return None
        return guard.overlay_for(working)

    def draw(row, working=None):
        if constraint is not None:
            row = constraint.mask_logits_row(row)
        overlay = guard_overlay(tokens if working is None else working)
        if native_draw and overlay is None:
            token = draw_native(row, rng)
        elif controls is not None:
            token = controls.draw(row, rng, token_counts=counts, penalty_overlay=overlay)
        else:
            token, _ = _sample_from_logits(
                row, sampler, rng, token_counts=counts, penalty_overlay=overlay
            )
        if constraint is not None:
            constraint.advance(token)
        counts[token] += 1
        return token

    service, request, owner = _SOLO_BATCH.get() or (None, None, None)
    can_join = service is not None and dflash2_eligible and batch_dflash2_enabled()
    solo_times = []

    def stream(batch):
        if can_join:
            solo_times.extend([perf_counter()] * len(batch))
        if repetition is not None:
            repetition.stream(tokens)
        elif token_callback:
            visible = [token for token in batch if token not in stop]
            if visible:
                token_callback(visible)

    def draft_commit_limit(emitted):
        if abort_check and abort_check():
            return 0
        if guard is not None and not guard.dormant:
            kept = []
            working = JoinedTokens(tokens, kept)
            for token in emitted:
                kept.append(token)
                guard.observe(working)
                if guard.steering_active:
                    return len(kept)
        return len(emitted)

    def device_draw(row_logits, position):
        token, valid = checked_device_draw(row_logits, position=position, seed=round_seed,
                                           temperature=target_temperature, controls=controls, filters=filters)
        if not valid:
            return draw(row_logits)
        counts[token] += 1
        if controls is not None:
            controls.observe(token)
        return token

    # Emit token #1 IMMEDIATELY after prefill finishes (before synchronous session-bank
    # prompt commit and DFlash2 tap seeding) so TTFT pays ZERO post-prefill bookkeeping tax.
    # ``cache`` remains completely untouched at the exact prompt-end state until the decode
    # loop begins below, preserving 100% identical session-bank semantics.
    first_tok_started = perf_counter()
    if max_tokens and not (abort_check and abort_check()):
        row = logits.reshape(-1, logits.shape[-1])[-1]
        use_device = device_ok and (guard is None or not guard.steering_active)
        tokens.append(device_draw(row, len(prompt_ids)) if use_device else draw(row, tokens))
        if guard is not None:
            guard.observe(tokens)
        if first_token_logprobs_top_k is not None:
            first_logprobs = first_token_logprobs(
                row, token_id=tokens[0], top_k=first_token_logprobs_top_k
            )
        stream(tokens)
    first_tok_s = max(0.0, perf_counter() - first_tok_started)

    dflash_ctx = finish_prefill(
        rt, dflash_ctx, hidden, len(prompt_ids), prompt.cached_tokens, prompt.suffix_tokens, history
    )
    prefill_async = (
        cache_arrays(cache[rt.trunk_entries :])
        if rt.drafter is not None and len(cache) > rt.trunk_entries
        else []
    )
    if isinstance(hidden, mx.array):
        prefill_async.append(hidden)
    if prefill_async:
        mx.async_eval(*prefill_async)
    prompt_commit = {}
    if (
        commit_prompt_state_to_bank
        and session_bank is not None
        and session_id
        and (
            prompt.suffix_tokens
            # An identical prompt took its conversation's only copy as a lease: banked again
            # (a lease and the prompt-end anchor, no copy) before the answer decodes into it,
            # so a cancelled answer leaves the conversation where it was.
            or (one_copy_store(rt) and str(prompt.restore_mode).endswith("reference_lease"))
        )
        and not prompt.prefill_store_snapshot.get("stored")
    ):
        prompt_commit = _commit_ar_prompt_state(
            rt,
            prompt_ids,
            prompt,
            session_bank=session_bank,
            session_id=session_id,
            template_hash=session_template_hash,
            draft_head_identity=session_draft_head_identity,
            policy_fingerprint=session_policy_fingerprint,
            vision_splice=vision_splice,
        )
    use_dflash2 = dflash_ctx is not None
    reply_boundaries = (
        session_bank.reply_prompt_boundaries(prompt.gdn_boundaries)
        if isinstance(session_bank, DraftPromptBank)
        else tuple(prompt.gdn_boundaries or ())
    )
    if (use_dflash2 and capture_final_state and session_id
            and isinstance(session_bank, DraftPromptBank)):
        if commit_prompt_state_to_bank or store_prefix_snapshot is not False:
            session_bank.capture_reply_anchor(reply_boundaries, max_tokens)
        elif session_bank.frozen is not None or session_bank.inherited_anchors:
            session_bank.capture_reply_anchor(reply_boundaries, max_tokens, allow_copy=False)
    dflash2_verifier = None
    if use_dflash2:
        dflash2_verifier = getattr(rt, "dflash2_verifier", None)
        if dflash2_verifier is None:
            from .dflash2.fast_verify import FastTreeVerifier

            dflash2_verifier = FastTreeVerifier(rt)
    # With per-round depth selected, the proposal count is chosen before its draws from
    # the yield of earlier rounds, context length, and this Mac's round costs (refined between
    # requests by DepthTableCheck, or timed at load; RC6's table when the fast path is off),
    # frozen for the lifetime of this request so every seeded round stays deterministic.
    table_check = getattr(rt, "depth_table_check", None)
    effective_costs = (
        (table_check.effective_table() if table_check is not None and hasattr(table_check, "effective_table") else None)
        or getattr(rt, "round_cost_ms", None)
        or fast_draft.RC6_COST_MS_2K
    )
    depth_control = (
        fast_draft.DepthByYield(cost_ms=effective_costs, max_depth=rt.drafter.width - 1)
        if depth is None and rt.drafter is not None and not use_dflash2
        else None
    )
    if depth_control is not None:
        depth_control.follow(prompt_ids)
        if tokens:
            depth_control.follow(tokens)
    flexible_kind = flexible_kind_of(target_temperature, depth_control is not None, seed_explicit)
    copy = PromptCopy(
        prompt_ids,
        rt=rt,
        # The fast step verifies up to 32 rows, every row equal to the one-row step. RC6's path, and a pack whose
        # stage A or MLP read still takes the reference product on some visit, keep the drafter's 8-row block.
        rungs=copied_rounds.ladder("inkling", tensor_units=bool(getattr(getattr(dflash2, "budget", None), "nax", False)),
                                   greedy=target_temperature <= 0.0) if use_dflash2
        else copied_rounds.ladder("inkling heads", greedy=target_temperature <= 0.0, widest=MAX_PANEL if fast_enabled() and getattr(rt, "fast", None) is not None
                                  and wide_rows_exact(rt.model, stage_spec()) else rt.drafter.width if rt.drafter is not None else 0),
        image_pad=getattr(vision_splice, "image_pad_token_id", None),
        steady=seed_explicit or target_temperature <= 0.0,
    )

    tape = RouteTape()
    eval_rows = settle_owner_work

    def commit(cache, features, tapes, kept, total, done=False):
        # done: a committing round already wrote its kept rows inside its program.
        if not done:
            rt.commit(cache, features, tapes, kept, total)
    if tape.enabled:
        tape.emit("route", "header", None, {
            "verify_core": "InklingRuntime.verify", "commit_core": "InklingRuntime.commit",
            "speculative_depth": depth if depth is not None else "auto", "max_tokens": int(max_tokens),
            "prompt_tokens": len(prompt_ids), "cached_tokens": prompt.cached_tokens,
            "new_prefill_tokens": prompt.suffix_tokens, "cache_source": prompt.cache_source,
            "mtp_history_policy": "cycle", "cache_class": type(cache[0]).__name__ if cache else None,
            "target_draw": ("device_ratio" if device_ok else ("draw_native" if native_draw else "_sample_from_logits")),
            "device_round_decline": device_decline,
            "round_program": round_program_on, "round_commit": round_program_on and round_commit_on,
            "draft_clock": "host_submission", "verify_clock": "includes_pending_draft",
            "vision_splice": vision_splice is not None, "constraint_active": constraint is not None,
            "thinking_guard": guard is not None,
            "v3_toggles": v3_toggle_state(),
            "sampler": {"temperature": float(sampler.temperature), "top_p": float(sampler.top_p),
                        "top_k": int(sampler.top_k)},
        })
        verify_submitted = scores_ready = 0.0
        previous_declines = {}

        def eval_rows(rows):
            nonlocal verify_submitted, scores_ready
            verify_submitted = perf_counter()
            settle_owner_work(rows)
            scores_ready = perf_counter()

        def commit(cache, features, tapes, kept, total, done=False):
            commit_start = perf_counter()
            if not done:
                rt.commit(cache, features, tapes, kept, total)
            committed = perf_counter()
            # A stop or cancellation can discard unexamined rows without rejecting a draft.
            offered, matched = total - 1, kept - 1
            rejected = kept if min(len(emitted), offered) > matched else None
            slots = sum(len(tape_visit) for tape_visit in (tapes or ()))
            declines = counter_deltas(previous_declines, copy.declines)
            previous_declines.update(copy.declines)
            tape.emit("route", "round", rounds - 1, {
                "complete": True, "verify_route": "inkling_block_verify",
                "verify_core": "InklingRuntime.verify", "commit_core": "InklingRuntime.commit",
                "proposal_source": "prompt_copy" if copied is not None else "dspark",
                "draft_core": "PromptCopy.propose" if copied is not None else "Drafter.propose",
                "verify_width": total, "accepted_depths": matched, "rejected_at_depth": rejected,
                "drafts": [
                    {"depth": i, "accepted": (i <= matched) if i <= len(emitted) else None,
                     "accept_probability": None}
                    for i in range(1, total)
                ],
                "bonus_token": len(emitted) > offered, "target_draws": len(emitted),
                "commit_route": ("in_round" if done else "capture_commit" if kept < total else "verify_retained"),
                "committed_rows": kept, "kv_tail_rows_trimmed": total - kept,
                "conv_tape_slots": slots, "conv_slots_restored": slots if kept < total else 0,
                "draft_history": "Drafter.observe",
                # How the verify step was served: replayed natively, recording, checking, the
                # MLX graph or declined, and why (per-round attribution for the Pulse rows).
                "engine": engine_site.last_route(),
                # Whether the whole round ran as one native program (lane L7), and why not.
                "round": ({"route": "declined", "reason": program_decline, "proposals": total - 1}
                          if program_decline and copied is None and use_device else round_program.last_route()),
                "fallback_deltas": {"prompt_copy_decline": declines} if declines else {},
                # Host seconds. Verify includes the existing logits synchronization.
                # Commit ends on return from the existing cache update and draft observation.
                "timing_s": (
                    {"proposal": proposal_s, "verify_forward": round_verify_forward_s,
                     "verify_logits_eval": round_eval_s,
                     "target_draw_accept": max(0.0, commit_start - eval_done),
                     "commit": committed - commit_start}
                    if served is not None
                    else {"proposal": proposal_s,
                          "verify_forward": (verify_forward_done - verify_started) if verify_sync
                                            else (verify_submitted - verify_started),
                          "verify_logits_eval": scores_ready - verify_submitted,
                          "target_draw_accept": commit_start - scores_ready,
                          "commit": committed - commit_start}
                ),
            })

    decode_start = perf_counter() - first_tok_s
    _buffer_limits.decode_enter()
    pending = bool(tokens)
    boundary = Boundary(tokens, cache, len(prompt_ids))
    dflash2_drafter = getattr(dflash2, "drafter", None) if use_dflash2 else None
    dflash2_draft_acc = _empty_dflash2_counter_acc()
    dflash2_verify_acc = _empty_dflash2_counter_acc()
    spec_hook = _SPECULATION_HOOK.get()
    last_spec_mode: str | None = None
    if use_dflash2:
        while (
            pending
            and (repetition is None or repetition.result is None)
            and len(tokens) < max_tokens
            and tokens[-1] not in stop
        ):
            yield boundary
            if abort_check and abort_check():
                break
            if service is not None:
                _yield_inkling_owner(owner)
                if request.cancel_requested():
                    capture_final_state = False
                    break
                peer = service._late_peer(len(prompt_ids) + len(tokens)) if can_join else None
                if peer is not None:
                    # The last emitted token is the pending anchor in both
                    # decoders. Move all other state without replaying it.
                    slot = _BatchSlot(request, stop_tokens=stop, prompt_copy=copy)
                    slot.adopt_prompt(prompt)
                    slot.prompt_commit = prompt_commit
                    slot.prefill_chunk_size, slot.prefill_steps = _prefill_chunk_size(), prefill_steps
                    slot.created_s, slot.decode_started_s = start, decode_start
                    slot.tokens, slot.token_times, slot.counts = tokens, solo_times, counts
                    slot.rng, slot.guard, slot.controls = rng, guard, controls
                    slot.repetition = repetition
                    if repetition is not None:
                        repetition.callback = request.token_callback
                    slot.dflash_ctx, slot.dflash_history = dflash_ctx, history
                    slot.live_speculation_mode = last_spec_mode
                    # Before this turn's first tree, the bridge only knows earlier turns.
                    slot.dflash_calib = deepcopy(dflash2.calib) if rounds else TreeCalib()
                    if capture_final_state and isinstance(session_bank, DraftPromptBank):
                        slot.reply_bank = session_bank
                        slot.prompt_boundary_logits = prompt.logits
                        slot.prompt_boundaries = reply_boundaries
                    slot.rounds = slot.dflash2_rounds_run = rounds
                    slot.drafted, slot.accepted, slot.rejects = drafted, accepted, rejects
                    slot.draft_s, slot.verify_s, slot.verify_forward_s = draft_s, verify_s, verify_forward_s
                    metrics, _, _ = _dflash2_stage_metrics_from_delta(
                        {}, dflash2_draft_acc, {}, dflash2_verify_acc, fallback_rounds=rounds,
                    )
                    slot.dflash2_draft_native = slot.dflash_native_widths[1] = metrics["draft_native_rounds"]
                    slot.dflash2_verify_native = slot.dflash_native_verify_widths[1] = metrics["verify_native_rounds"]
                    slot.dflash2_draft_total = slot.dflash_widths[1] = metrics["draft_total_rounds"]
                    slot.dflash2_verify_total = slot.dflash_verify_widths[1] = metrics["verify_total_rounds"]
                    slot.dflash2_decline_counters = metrics["decline_counters"]
                    raise _JoinBatch(slot, peer)
            anchor = tokens[-1]
            round_started = perf_counter()
            remaining = max_tokens - len(tokens)
            steer_active = guard is not None and guard.steering_active
            if steer_active:
                if spec_hook is not None and last_spec_mode != "off":
                    last_spec_mode = "off"
                    spec_hook("off")
                with attention_phase("decode_verify"):
                    with observe_dflash2_prefill(dflash_ctx):
                        result = rt.forward_ar(
                            mx.array([[anchor]]),
                            cache=cache,
                            logits_keep=1,
                            return_hidden=capture_final_state,
                        )
                    if capture_final_state:
                        logits, hidden = result
                    else:
                        logits = result
                    if rt.drafter is not None and len(cache) > rt.trunk_entries:
                        bundled_steer = cache_arrays(cache[rt.trunk_entries :])
                        if bundled_steer:
                            mx.async_eval(*bundled_steer)
                    pending = False
                    if abort_check and abort_check():
                        break
                    last_row = logits.reshape(-1, logits.shape[-1])[-1]
                    token = draw(last_row, tokens)
                tokens.append(token)
                guard.observe(tokens)
                pending = True
                cost = perf_counter() - round_started
                copy.observe(0, 0, len(tokens), cost)
                stream([token])
                continue

            with attention_phase("decode_verify"):
                copied = copy.propose(tokens, remaining)
                copy_alone = copied is not None
                if not copy_alone:
                    copied = copy.beside(min(remaining, copied_rounds.TREE_WORDS))
                step_draft_before = (
                    _snapshot_dflash2_counter_dict(dflash2_drafter.draft_replay_stats())
                    if dflash2_drafter is not None
                    and callable(getattr(dflash2_drafter, "draft_replay_stats", None))
                    else {}
                )
                step_verify_before = (
                    _snapshot_dflash2_counter_dict(dflash2_verifier.stats())
                    if dflash2_verifier is not None
                    and callable(getattr(dflash2_verifier, "stats", None))
                    else {}
                )
                def _observe_bundled_draft(kept_captures):
                    rt.drafter.observe(kept_captures, cache[rt.trunk_entries :])
                    return cache_arrays(cache[rt.trunk_entries :])

                try:
                    out = dflash2.step(
                        target_verify_fn=lambda tree: dflash2_verifier.verify(
                            tree, cache, capture_ids=dflash2.capture_ids
                        ),
                        embed_fn=rt.model.embed_tokens,
                        target_unembed=rt.model.unembed,
                        anchor_id=anchor,
                        ctx=dflash_ctx,
                        context_len=len(prompt_ids) + len(tokens),
                        temperature=target_temperature,
                        top_p=float(sampler.top_p),
                        top_k=int(sampler.top_k or 0),
                        min_p=float(sampler.min_p or 0.0),
                        copy_ids=copied,
                        copy_alone=copy_alone,
                        commit_limit=draft_commit_limit if abort_check or guard is not None else None,
                        stop_token_ids=stop,
                        remaining=remaining,
                        rng=rng,
                        use_metal=dflash2_metal,
                        post_commit_observe=(
                            _observe_bundled_draft
                            if capture_final_state and rt.drafter is not None
                            else None
                        ),
                    )
                finally:
                    step_draft_after = (
                        _snapshot_dflash2_counter_dict(dflash2_drafter.draft_replay_stats())
                        if dflash2_drafter is not None
                        and callable(getattr(dflash2_drafter, "draft_replay_stats", None))
                        else {}
                    )
                    step_verify_after = (
                        _snapshot_dflash2_counter_dict(dflash2_verifier.stats())
                        if dflash2_verifier is not None
                        and callable(getattr(dflash2_verifier, "stats", None))
                        else {}
                    )
                    _accumulate_dflash2_counter_delta(
                        dflash2_draft_acc,
                        step_draft_before,
                        step_draft_after,
                        counter_keys=_DFLASH2_DRAFT_COUNTER_KEYS,
                    )
                    _accumulate_dflash2_counter_delta(
                        dflash2_verify_acc,
                        step_verify_before,
                        step_verify_after,
                        counter_keys=_DFLASH2_VERIFY_COUNTER_KEYS,
                    )
                rounds += 1
                draft_s += float(out.draft_s)
                verify_forward_s += float(out.verify_forward_s)
                verify_s += float(out.verify_s)
                emitted = out.emitted_tokens
                if emitted and abort_check and abort_check():
                    # Verification already committed a private tail the client never saw.
                    # Keep the banked prompt, never offer that tail as a reply checkpoint.
                    capture_final_state = False
                    break
                if spec_hook is not None:
                    round_mode = "block-drafter" if int(out.proposed_nodes) > 0 else "off"
                    if round_mode != last_spec_mode:
                        last_spec_mode = round_mode
                        spec_hook(round_mode)
                for token in emitted:
                    counts[token] += 1
                    if controls is not None:
                        controls.observe(token)
                if repetition is not None:
                    repetition.observe(tokens, emitted)
                tokens.extend(emitted)
                drafted += int(out.proposed_nodes)
                accepted += int(out.accepted_drafts)
                rejects += max(0, min(int(out.proposed_nodes), len(emitted)) - int(out.accepted_drafts))
                tree_widths.append(int(out.tree_width))
                if out.copy_spliced:
                    copy_spliced_rounds += 1
                if out.last_logits is not None:
                    logits = out.last_logits
                pending = bool(emitted)
                if not pending and capture_final_state and out.kept_captures:
                    hidden = mx.concatenate([tap[:, -1:] for tap in out.kept_captures], axis=-1)
            round_s = perf_counter() - round_started
            if emitted:
                stream(emitted)
                copy.observe_tree(
                    out.copy_credit if copied else None, out.tree_width, len(tokens), round_s,
                    streamed=token_callback is not None and repetition is None,
                    native=dflash2_verifier.last_route.startswith("fast_native"),
                )
            if tape.enabled:
                tape.emit("route", "round", rounds - 1, {
                    "complete": True,
                    "verify_route": "inkling_dflash2_tree_verify",
                    "verify_core": f"FastTreeVerifier.{dflash2_verifier.last_route}",
                    "commit_core": "compact_tree_kv_conv_into_state",
                    "proposal_source": "dflash2_copy" if out.copy_spliced else "dflash2",
                    "draft_core": "DFlash2Bridge.step",
                    "verify_width": int(out.tree_width),
                    "accepted_depths": int(out.accepted_drafts),
                    "committed_rows": int(out.kept_rows),
                    "target_draws": len(emitted),
                    "copy_spliced": bool(out.copy_spliced),
                    "timing_s": {
                        "proposal": float(out.draft_s),
                        "verify_forward": float(out.verify_forward_s),
                        "verify_total": float(out.verify_s),
                    },
                })
    while (
        not use_dflash2
        and pending
        and (repetition is None or repetition.result is None)
        and len(tokens) < max_tokens
        and tokens[-1] not in stop
        and not (constraint and constraint.stopped)
    ):
        # The round boundary: a driver of several streams runs the others' rounds here.
        yield boundary
        if abort_check and abort_check():
            break
        # A declined block draft still owns the pump until this request ends.
        if service is not None:
            _yield_inkling_owner(owner)
            if request.cancel_requested():
                capture_final_state = False
                break
        anchor = tokens[-1]
        round_started = perf_counter()
        # This round's routes only: a copy, host or program round must not carry the last call's.
        engine_site.reset_route()
        round_program.reset_route()
        remaining = max_tokens - len(tokens)
        steer_active = guard is not None and guard.steering_active
        use_device = device_ok and not steer_active
        copied = None if steer_active else copy.propose(tokens, remaining, constraint)
        selected_depth = (
            depth_control.choose(remaining, context_tokens=len(prompt_ids) + len(tokens))
            if depth_control is not None
            else depth
        )
        if copied is None and selected_depth == 0:
            if spec_hook is not None and last_spec_mode != "off":
                last_spec_mode = "off"
                spec_hook("off")
            with attention_phase("decode_verify"):
                result = rt.forward_ar(mx.array([[anchor]]), cache=cache, logits_keep=1,
                                       return_hidden=capture_final_state)
                if capture_final_state:
                    logits, hidden = result
                else:
                    logits = result
                # Keep the draft history current even on a long run of single-token steps.
                settle_owner_work(logits, cache_arrays(cache[rt.trunk_entries :]))
                pending = False
                if abort_check and abort_check():
                    break
                last_row = logits.reshape(-1, logits.shape[-1])[-1]
                token = (device_draw(last_row, len(prompt_ids) + len(tokens)) if use_device
                         else draw(last_row, tokens))
            tokens.append(token)
            if guard is not None:
                guard.observe(tokens)
            pending = True
            cost = perf_counter() - round_started
            copy.observe(0, 0, len(tokens), cost)
            if depth_control is not None:
                depth_control.observe(0, 0, [token])
            stream([token])
            continue
        position = len(prompt_ids) + len(tokens)
        law = served = None
        if copied is None and use_device and round_program_on and program_decline:
            count(f"round.decline.{program_decline}")
        elif copied is None and use_device and round_program_on:
            # The whole round (proposals, verify and decision) as one native program where one
            # is live (lane L7); otherwise the same round from the pieces below, same law.
            served = yield RoundRequest(
                rt,
                anchor,
                cache,
                min(selected_depth, remaining),
                position=position,
                seed=round_seed,
                temperature=target_temperature,
                draft_temperature=draft_temperature,
                commit=round_commit_on,
                stops=stop,
                remaining=remaining,
                flexible=flexible_kind,
                rate=depth_control.rate() if depth_control is not None else None,
                filters=filters,
                draft_filters=draft_filters,
                rewind_possible=bool(
                    abort_check is not None or guard is not None or repetition is not None
                ),
                env_overrides=_env_overrides,
            )
        if served is not None:
            block = proposed = served.block
            device_proposal_rounds += 1
        elif copied is None and use_device:
            # Proposals drawn on the GPU from the drafter's soft-capped law at the draft
            # temperature; the law comes back for the acceptance test.
            with attention_phase("decode_verify"):
                proposed, law = fast_draft.propose(
                    rt.drafter, rt.model, anchor, cache[rt.trunk_entries :], min(selected_depth, remaining),
                    position=position, seed=round_seed, temperature=draft_temperature,
                    shape=(None if controls is None else
                           (lambda scores: controls.shape_scores(scores, draft_temperature,
                                                                 defer_min_p=draft_filters is not None))),
                    filters=draft_filters,
                )
                block = mx.concatenate((mx.array([anchor], mx.int32), proposed))
                mx.async_eval(block)
            device_proposal_rounds += 1
        elif copied is None:
            with attention_phase("decode_verify"):
                proposed = rt.drafter.propose(
                    rt.model, anchor, cache[rt.trunk_entries :], min(selected_depth, remaining),
                    **proposals.options(counts),
                )
                block = mx.concatenate((mx.array([anchor]), proposed.astype(mx.int32)))
                # Verification can build its graph while the GPU finishes the proposals.
                mx.async_eval(block)
            device_proposal_rounds += 1
        else:
            block = [anchor, *copied]
            proposed = mx.array(copied, mx.int32)
        drafted += len(block) - 1
        if spec_hook is not None:
            round_mode = "mtp" if len(block) > 1 else "off"
            if round_mode != last_spec_mode:
                last_spec_mode = round_mode
                spec_hook(round_mode)
        t_after_propose = perf_counter()
        verify_started = t_after_propose
        verify_forward_done = t_after_propose
        verify_sync = False
        if served is not None:
            rows, features, tapes = served.rows, served.features, served.pending
        elif copied is not None and copy_rounds_shared():
            proposal_s = max(0.0, t_after_propose - round_started)
            # A copy round's verify: the driver serves it (alone: this very call; in company: maybe inside a
            # shared step, the same rows).
            rows, features, tapes = yield VerifyRequest(
                rt, block, cache, env_overrides=_env_overrides
            )
            verify_forward_done = perf_counter()
            verify_sync = engine_site.last_route().get("route") in ("native", "recording", "verifying")
        else:
            proposal_s = max(0.0, t_after_propose - round_started)
            with attention_phase("decode_verify"):
                rows, features, tapes = rt.verify(block, cache)
            verify_forward_done = perf_counter()
            verify_sync = engine_site.last_route().get("route") in ("native", "recording", "verifying")
        with attention_phase("decode_verify"):
            verified_rows = rows
            decision = None
            width = len(block) if isinstance(block, list) else int(block.shape[0])
            if use_device and width > (fast_round.WIDE_ROWS if wide_decision else fast_round.MAX_ROWS):
                # A copy round wider than the device decision's 8 rows: the host decides it
                # (exact under the seed-match rule; counted), the step stays fast.
                count("decision.host.wide_copy")
            elif use_device:
                if width > fast_round.MAX_ROWS:
                    count("decision.device.wide_copy")
                decoded = getattr(served, "decoded_packet", None) if served is not None else None
                if decoded is not None:
                    # Live native Engine.step_round already decoded the packet straight from
                    # unified memory: skip the second NumPy read while ticking the stall watchdog.
                    _owner_progress_tick()
                    decision = fast_round.Decision(
                        int(decoded[0]),
                        int(decoded[1]),
                        list(decoded[2]),
                        list(decoded[3]),
                    )
                else:
                    packet = (served.packet if served is not None else
                              fast_round.decide(controls.rows(rows, proposed, defer_min_p=filters is not None)
                                                if controls is not None else rows,
                                                proposed, position=position, seed=round_seed,
                                                temperature=target_temperature, draft=law, filters=filters))
                    # The round's only read; the owner's eval keeps the stall watchdog ticking.
                    decision = fast_round.read_packet(packet, width, settle=eval_rows)
                if decision.status in nucleus.REFUSALS:
                    # The GPU accepted this prefix. The first uncertain target law
                    # starts the host walk. A later proposal cannot undo an earlier draw.
                    count(f"decision.host.{nucleus.REFUSALS[decision.status]}")
                    device_fallback_rounds += 1
                    host_rounds += 1
                elif decision.status:
                    decision = None  # non-finite rows: the host draw below raises the product's error
                    device_fallback_rounds += 1
                else:
                    device_rounds += 1
            v3_result = None
            if decision is None:
                use_v3_grammar = bool(
                    constraint is not None
                    and v3_grammar_ok
                    and not steer_active
                    and not constraint.stopped
                )
                use_v3_explicit = bool(
                    v3_spec_verify
                    and constraint is None
                    and not steer_active
                    and verify_strategy != "target_prefix"
                    and (draft_sampler is None or float(getattr(draft_sampler, "temperature", 0.0) or 0.0) <= 0.0)
                )
                if use_v3_grammar or use_v3_explicit:
                    guesses = block.tolist()[1:] if copied is None else copied
                    v3_result = _verify_round_with_v3_spec_verifier(
                        rt=rt,
                        rows=rows,
                        anchor=anchor,
                        guesses=guesses,
                        position=position,
                        seed=round_seed,
                        sampler=sampler,
                        constraint=constraint if use_v3_grammar else None,
                        counts=counts,
                        seen_tokens=[*prompt_ids, *tokens],
                        stop=stop,
                        max_tokens_total=max_tokens,
                        emitted_so_far=len(tokens),
                        copied_round=copied is not None,
                        commit_epoch=rounds + 1,
                    )
                    if use_v3_grammar:
                        v3_grammar_rounds += 1
                        count("decision.v3_grammar_gpu")
                    else:
                        v3_verifier_rounds += 1
                        count("decision.v3_spec_verify")
                    device_rounds += 1
                else:
                    host_rounds += 1
                    eval_rows(rows)
                    guesses = block.tolist()[1:] if copied is None else copied
            else:
                guesses = decision.tokens[: decision.accepted]
            eval_done = perf_counter()
            if served is not None:
                # A fused round_program executes draft, verify forward, and decision in one command
                # buffer (or lazily through read_packet). Split its wall span with load-calibrated
                # stage shares so Speed Truth and Verify Waterfall stay accurate without per-round syncs.
                fused_s = max(0.0, eval_done - round_started)
                d_share = getattr(served, "draft_share", None)
                vf_share = getattr(served, "verify_forward_share", None)
                if d_share is None or vf_share is None:
                    d_share, vf_share = round_program.stage_shares(
                        rt, width - 1, committed=bool(getattr(served, "committed", False)),
                    )
                else:
                    d_share, vf_share = round_program._clamp_stage_shares(d_share, vf_share)
                proposal_s = fused_s * d_share
                round_verify_forward_s = fused_s * vf_share
                round_eval_s = max(0.0, fused_s - proposal_s - round_verify_forward_s)
            else:
                round_verify_forward_s = (
                    max(0.0, verify_forward_done - verify_started)
                    if verify_sync
                    else max(0.0, eval_done - verify_started)
                )
                round_eval_s = max(0.0, eval_done - verify_forward_done) if verify_sync else 0.0
            rounds += 1
            emitted, kept = [], 1
            pending = False
            if v3_result is not None:
                offered = width - 1
                v3_accepted = len(v3_result.accepted_tokens)
                for pos, token in enumerate(v3_result.emitted_tokens):
                    if len(tokens) + len(emitted) == max_tokens or (abort_check and abort_check()):
                        break
                    if constraint is not None:
                        constraint.advance(token)
                    counts[token] += 1
                    if controls is not None:
                        controls.observe(token)
                    emitted.append(token)
                    repeated = repetition is not None and repetition.observe(tokens, emitted) is not None
                    engaged_now = False
                    if guard is not None:
                        guard.observe(JoinedTokens(tokens, emitted))
                        engaged_now = guard.steering_active
                    grammar_done = bool(constraint is not None and constraint.stopped)
                    stopping = repeated or token in stop or grammar_done or len(tokens) + len(emitted) == max_tokens
                    if engaged_now and not stopping and pos < v3_accepted:
                        # Stop accepting unsteered drafts at the exact thinking budget; leave
                        # this token pending so the next round forces the close sequence.
                        pending = True
                        break
                    if pos < v3_accepted:
                        accepted += 1
                        kept += 1
                    else:
                        rejects += int(pos < offered)
                        pending = True
                        break
                    if repeated or token in stop or grammar_done:
                        break
                rows = None
            elif decision is not None:
                offered = width - 1
                host_suffix = decision.status in nucleus.REFUSALS
                decided_tokens = decision.tokens[:decision.accepted] if host_suffix else decision.tokens
                for pos, token in enumerate(decided_tokens):
                    if len(tokens) + len(emitted) == max_tokens or (abort_check and abort_check()):
                        break
                    counts[token] += 1
                    if controls is not None:
                        controls.observe(token)
                    emitted.append(token)
                    repeated = repetition is not None and repetition.observe(tokens, emitted) is not None
                    engaged_now = False
                    if guard is not None:
                        guard.observe(JoinedTokens(tokens, emitted))
                        engaged_now = guard.steering_active
                    stopping = repeated or token in stop or len(tokens) + len(emitted) == max_tokens
                    if engaged_now and not stopping and pos < decision.accepted:
                        # Stop accepting unsteered device proposals right at the thinking
                        # budget; leave this token pending so the next host round forces
                        # the close sequence immediately after it.
                        pending = True
                        break
                    if pos < decision.accepted:
                        accepted += 1
                        kept += 1
                    else:
                        rejects += int(pos < offered)
                        pending = True
                        break
                    if repeated or token in stop:
                        break
                if (
                    host_suffix
                    and not pending
                    and len(emitted) == decision.accepted
                    and not (
                        emitted and (emitted[-1] in stop or (repetition is not None and repetition.result is not None))
                    )
                ):
                    rows = verified_rows[decision.accepted:]
                    eval_rows(rows)
                    guesses = block.tolist()[1 + decision.accepted:] if copied is None else copied[decision.accepted:]
                else:
                    rows = None
            # Emit the target draw on both branches. A match only lets us read the next verified row.
            # The native draw's rows are computed ahead on worker threads while the walk draws in
            # order (the same FP64 operations, so the same tokens): a wide copy round walks up to
            # 32 rows of about 1 ms each on the host while the GPU waits.
            ahead = (NativeDrawsAhead(rows) if rows is not None and native_draw and constraint is None
                     and not steer_active and width > 1 else None)
            for pos, row in enumerate(rows if rows is not None else ()):
                if len(tokens) + len(emitted) == max_tokens or (
                    abort_check and abort_check()
                ):
                    break
                working = [*tokens, *emitted]
                if ahead is None or (guard is not None and guard.steering_active):
                    token = draw(row, working)
                else:
                    token = ahead.draw(pos, rng)
                    counts[token] += 1
                emitted.append(token)
                repeated = repetition is not None and repetition.observe(tokens, emitted) is not None
                if guard is not None:
                    guard.observe(JoinedTokens(tokens, emitted))
                if pos < len(guesses) and guesses[pos] == token:
                    accepted += 1
                    kept += 1
                else:
                    rejects += int(pos < len(guesses))
                    pending = True
                    break
                if repeated or token in stop or (constraint and constraint.stopped):
                    break
            if ahead is not None:
                ahead.close()
            committed_in_round = served is not None and served.committed
            if committed_in_round and kept != served.kept:
                # A cut the device cannot see (a cancellation, the opt-in repetition guard): the
                # round's writes are undone and the stock commit writes the loop's count (counted).
                served.rewind(kept)
            by_driver = (not committed_in_round and getattr(tapes, "panel", None) is not None
                         and shared_commit_enabled())
            if not by_driver:
                commit(cache, features, tapes, kept, len(block), done=committed_in_round)
                logits = verified_rows[kept - 1][None, None]
                if capture_final_state and not pending:
                    hidden = mx.concatenate([h[:, kept - 1 : kept] for h in features], axis=-1)
        if by_driver:
            # Verified inside a shared step: the driver commits every such stream's rows together (alone, it
            # serves this very call).
            yield CommitRequest(
                rt, cache, features, tapes, kept, len(block), env_overrides=_env_overrides
            )
            with attention_phase("decode_verify"):
                commit(cache, features, tapes, kept, len(block), done=True)
                logits = verified_rows[kept - 1][None, None]
                if capture_final_state and not pending:
                    hidden = mx.concatenate([h[:, kept - 1 : kept] for h in features], axis=-1)
        tokens.extend(emitted)
        round_s = perf_counter() - round_started
        copy.observe(len(copied) if copied is not None else 0, kept - 1, len(tokens), round_s)
        if depth_control is not None:
            if copied is None:
                depth_control.observe(len(block) - 1, kept - 1, emitted)
                # The table's price for this round against what it took (DepthTableCheck).
                table_check = getattr(rt, "depth_table_check", None)
                # A round in company (shared, or served in turn beside other streams) carries the other streams'
                # rows or turns in its wall time: it prices no depth of this one.
                if (table_check is not None and getattr(served, "route", None) != "shared"
                        and not _IN_COMPANY.get() and not warmup):
                    table_check.observe(len(block) - 1, round_s)
            else:
                depth_control.observe(0, 0, emitted)  # copy rounds only move the channel
        stream(emitted)
        round_end = perf_counter()
        draft_s += proposal_s
        verify_forward_s += round_verify_forward_s
        if served is not None:
            verify_s += max(0.0, (eval_done - round_started) - proposal_s) + max(0.0, round_end - eval_done)
            fused_rounds += 1
        else:
            verify_s += max(0.0, round_end - verify_started)
    if repetition is not None:
        repetition.stream(tokens, flush=True)
        if guard is not None:
            guard.observe(tokens)
        if depth_control is not None:
            depth_control.follow(tokens)
    control_stats = repetition.stats() if repetition is not None else {}
    repeated = bool(control_stats)
    if constraint is not None and constraint.stopped and tokens and tokens[-1] not in stop:
        control_stats["finish_stop_origin"] = "grammar_terminal"
    finish = (
        "stop"
        if repeated or (constraint is not None and constraint.stopped)
        else _finish_reason_from_tokens(
            tokens, stop_token_ids=stop, max_tokens=max_tokens
        )
    )
    final = None
    if capture_final_state and tokens and not repeated:
        if pending:
            with attention_phase("decode_verify"), observe_dflash2_prefill(dflash_ctx):
                logits, hidden = rt.forward_ar(
                    mx.array([[tokens[-1]]]), cache=cache, logits_keep=1, return_hidden=True
                )
        settle_owner_work(logits, hidden, cache_arrays(cache))
        final = GenerationFinalState(
            cache,
            logits,
            hidden,
            None,
            tuple(tokens),
            True,
            finish,
            prompt_boundary_logits=prompt.logits,
            prompt_gdn_boundaries=reply_boundaries,
            final_block_draft_ring=(
                session_bank.final_snapshot(prompt_ids, vision_splice, tokens)
                if use_dflash2 and isinstance(session_bank, DraftPromptBank) else None
            ),
            copied_index=copy.index(),
        )
    elif cache and one_copy_store(rt):
        pending_lease = cache_arrays(cache)
        if pending_lease:
            mx.async_eval(*pending_lease)
    decode_s, elapsed = perf_counter() - decode_start, perf_counter() - start
    dflash2_stage_kwargs: dict[str, object] = {}
    dflash2_draft_replay_delta: dict[str, object] = {}
    dflash2_fast_verify_delta: dict[str, object] = {}
    if use_dflash2:
        (
            dflash2_stage_kwargs,
            dflash2_draft_replay_delta,
            dflash2_fast_verify_delta,
        ) = _dflash2_stage_metrics_from_delta(
            {},
            dflash2_draft_acc,
            {},
            dflash2_verify_acc,
            fallback_rounds=rounds,
        )
    elif history.get("decline"):
        reason = "dflash2_" + history["decline"]
        dflash2_stage_kwargs.update(decline_counters={reason: 1}, top_decline_reason=reason)
    stats = GenerationStats(
        mode="mtp",
        generated_tokens=len(tokens),
        elapsed_s=elapsed,
        tok_s=len(tokens) / max(elapsed, 1e-9),
        decode_elapsed_s=decode_s,
        decode_tok_s=decode_rate(len(tokens), decode_s, initial_tokens=0) or 0.0,
        end_to_end_tok_s=len(tokens) / max(elapsed, 1e-9),
        runtime_mtp_enabled=True,
        draft_head_installed=True,
        drafted_tokens=drafted,
        accepted_drafts=accepted,
        rejected_drafts=rejects,
        draft_time_s=draft_s,
        verify_time_s=verify_s,
        verify_forward_time_s=verify_forward_s,
        verify_calls=rounds,
        speculative_depth=depth if depth is not None else 0,
        prompt_eval_time_s=prompt.prompt_eval_time_s,
        prompt_tps=prompt.suffix_tokens / max(prompt.prompt_eval_time_s, 1e-9),
        cached_tokens=prompt.cached_tokens,
        new_prefill_tokens=prompt.suffix_tokens,
        prefill_chunk_size=_prefill_chunk_size(),
        session_cache_hit=prompt.cache_hit,
        cache_source=prompt.cache_source,
        ssd_cache_hit=prompt.ssd_cache_hit,
        ssd_cached_tokens=prompt.ssd_cached_tokens,
        ssd_restore_s=prompt.ssd_restore_s,
        ssd_suffix_tokens=prompt.suffix_tokens if prompt.ssd_cache_hit else 0,
        cache_restore_time_s=prompt.cache_restore_time_s,
        cache_miss_reason=prompt.cache_miss_reason,
        session_restore_mode=prompt.restore_mode,
        session_prompt_prefix_bank_commit=prompt_commit,
        session_prefill_store=prompt.prefill_store_snapshot,
        session_restore_served=prompt.restore_served,
        inkling_target_draw=(
            "dflash2_tree_verify"
            if use_dflash2
            else ("device_ratio" if device_ok else ("native_full_vocabulary" if native_draw else "stock"))
        ),
        inkling_output_ids_sha256=(
            hashlib.sha256(token_id_bytes(tokens)).hexdigest()
            if os.environ.get("MTPLX_INKLING_RECEIPT_TOKEN_HASH") == "1" else None
        ),
        inkling_draft_sampling=(
            {
                "drafter": "dflash2",
                "history": history,
                "proposal_route": "dflash2_tree",
                "method": "sampled" if target_temperature > 0.0 else "argmax",
                "temperature": target_temperature,
                "draft_n": drafted,
                "draft_n_accepted": accepted,
                "accepted_per_round": (accepted / rounds) if rounds else 0.0,
                "emitted_per_round": (max(0, len(tokens) - 1) / rounds) if rounds else 0.0,
                "tree_width": (sum(tree_widths) / len(tree_widths)) if tree_widths else 0.0,
                "max_tree_width": max(tree_widths) if tree_widths else 0,
                "tree_widths": dict(Counter(tree_widths)),
                "copy_spliced_rounds": copy_spliced_rounds,
                "copy": copy.tree_sources,
                "fast_verify": dflash2_verifier.stats() if dflash2_verifier is not None else {},
                "fast_verify_request": dflash2_fast_verify_delta,
                "draft_replay": dflash2_draft_replay_delta,
                "v3_toggles": {
                    **v3_toggle_state(),
                    "v3_grammar_rounds": v3_grammar_rounds,
                    "v3_verifier_rounds": v3_verifier_rounds,
                    "v3_grammar_decline": v3_grammar_decline,
                },
                "draft_clock": "dflash2_round_split",
                "verify_clock": "dflash2_round_split",
            }
            if use_dflash2
            else {
                **({"history": history} if history else {}),
                **proposals.stats(drafted - copy.drafted),
                # What served the drafter's proposals: on the GPU at the draft temperature when the
                # device round decides, else the host proposal sampler (argmax unless one is set).
                **served_proposals(device_ok, draft_temperature, proposals, drafted - copy.drafted, draft_config=draft_config),
                "device_proposal_rounds": device_proposal_rounds,
                "host_copy_rounds": rounds - device_proposal_rounds,
                "depth_choices": dict(Counter(depth_control.choices)) if depth_control is not None else None,
                # Who decided each round: the GPU (one small read) or the host, and why.
                "device_round": {"rounds": device_rounds, "host_rounds": host_rounds,
                                 "host_fallback_rounds": device_fallback_rounds,
                                 "decline": device_decline, "rule": "ratio" if device_ok else "seed_match",
                                 "client_controls": list(controls.names) if controls is not None else [],
                                 "proposals": "sampled" if device_ok and draft_temperature > 0 else "argmax",
                                 "draft_temperature": draft_temperature if device_ok else None},
                "v3_toggles": {
                    **v3_toggle_state(),
                    "v3_grammar_rounds": v3_grammar_rounds,
                    "v3_verifier_rounds": v3_verifier_rounds,
                    "v3_grammar_decline": v3_grammar_decline,
                },
                "draft_clock": "calibrated_fused_split" if fused_rounds else "host_submission",
                "verify_clock": "calibrated_fused_split" if fused_rounds else "includes_pending_draft",
            }
        ),
        constraint_active=constraint is not None,
        constraint_completed=getattr(constraint, "completed", None),
        constraint_masked_steps=getattr(constraint, "masked_steps", 0),
        constraint_mask_time_s=getattr(constraint, "mask_time_s", 0.0),
        thinking_guard=(guard.summary() if guard is not None else {}),
        **dflash2_stage_kwargs,
        **control_stats,
        **copy.finish(tokens),
    )
    record_prefill(stats, prefill_steps)
    return GenerationOutput(
        tokens,
        completion_text(rt.tokenizer, [t for t in tokens if t not in stop]),
        stats,
        final,
        finish,
        first_logprobs,
    )
