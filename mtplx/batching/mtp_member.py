"""One request's MTP state machine. Only the model forwards are shared by the owner."""

from collections import Counter
import time

import mlx.core as mx
import numpy as np

from ..a3b_mtp_batch import A3BMTPBatchStreamResult
from ..dense_mrope import state_of
from .cohort_cache import CohortKV, merge_caches, reserve_member_cache
from ..engine.cohort_qwen35 import final_state
from ..fast_sampling import sparse_distributions_from_mlx_logits
from ..gdn_capture import commit_captured_prefix
from ..graphbank import DENSE_CAPACITY_STEP, _grows_in_steps, verify_growth_grant, verify_max_width
from ..generation import (
    PostcommitAbort,
    _distribution_from_mlx_logits,
    _long_cycle_stop,
    _installed_proposal_vocabulary,
    _restore_proposal_ids,
    _repetition_stop_config,
    _sample_draft_from_logits,
    _sample_from_logits,
    _trim_repeated_suffix,
)
from ..sampling import NonFiniteLogitsError, SparseDistribution, sample_from_distribution, verify_one_token


def read_members(logits, sampler):
    """Read all independent supports together. Each member consumes its own RNG only after acceptance."""
    if sampler.presence_penalty or sampler.frequency_penalty:
        # The next row's penalties depend on this member's actual accepted token.
        return None
    shape = logits.shape
    rows = logits.reshape(-1, shape[-1])
    if sampler.temperature <= 0:
        ids = mx.argmax(rows, axis=-1)
        bad = mx.logical_or(mx.any(mx.isnan(rows), axis=-1), mx.isinf(mx.max(rows, axis=-1)))
        mx.eval(ids, bad)
        reads = [None if invalid else token for token, invalid in zip(ids.tolist(), bad.tolist(), strict=True)]
    else:
        try:
            reads = sparse_distributions_from_mlx_logits(rows, sampler)
        except NonFiniteLogitsError:
            # A rejected suffix is never consumed. A live row will raise at its ordinary sampler boundary.
            return None
        if reads is None:
            return None
    return [reads[start : start + shape[1]] for start in range(0, len(reads), shape[1])]


def _advance(cache, count, *, rewind):
    """The cache contains the evaluated suffix. Keep exactly count entries from it."""
    for entry in cache:
        if isinstance(entry, CohortKV):
            entry.bounds[0] += count
            if rewind:
                entry.rows[0].offset = entry.bounds[0]


def member_steps(lane, request):
    geometry = lane.native_programs[0].geometry
    depth = lane.geometry.speculative_depth
    prepare = request.prepare_prompt or lane.prefill_request
    try:
        prompt = prepare(
            list(request.prompt_ids),
            abort_check=request.cancelled,
            vision_splice=request.vision_splice,
        )
    except PostcommitAbort:
        if not request.cancelled():
            raise
        return A3BMTPBatchStreamResult(request.request_id, (), "cancelled", terminal_perf_s=time.perf_counter())
    target, logits, hidden, history = prompt[:4]
    checkpoints = prompt[7]
    cache, mtp_cache = (
        merge_caches([target], geometry, activation_dtype=hidden.dtype),
        merge_caches([history], geometry, activation_dtype=hidden.dtype),
    )
    del prompt, target, history
    origin = state_of(request.vision_splice)
    if origin is not None:
        for entry in cache:
            if isinstance(entry, CohortKV):
                entry.rows[0].rope_delta = origin.delta
        if origin.mtp_aligned:
            for entry in mtp_cache:
                entry.rows[0].rope_delta = origin.delta
    verify_width = max(verify_max_width(), depth + 1)
    step = DENSE_CAPACITY_STEP if _grows_in_steps(lane.native_programs[0].runtime) else 0
    reserve_member_cache(cache, depth + 1, initial_dense_grant=verify_growth_grant(verify_width, request.max_tokens),
                         dense_capacity_step=step, verify=True)
    if request.on_decode_start:
        request.on_decode_start()
    proposal_ids, full_vocab = _installed_proposal_vocabulary(lane.native_programs[0].runtime.model)
    rng = np.random.default_rng(request.seed)
    tokens = []
    counts = Counter()
    cycles = accepted_total = rejected_total = drafted_total = 0
    pending = stop = repetition = None
    config = _repetition_stop_config(True) if request.repetition_stop else None
    long_cycle = _long_cycle_stop(config) if config else None

    def emit(token: int) -> None:
        nonlocal stop
        if request.cancelled():
            stop = "cancelled"
            return
        tokens.append(token)
        counts[token] += 1
        if request.on_tokens is None and request.on_token:
            request.on_token(token)
        if request.cancelled():
            stop = "cancelled"
        elif token in request.stop_token_ids:
            stop = "stop"
        elif len(tokens) >= request.max_tokens:
            stop = "length"

    def publish_cycle(start: int) -> None:
        nonlocal stop
        if request.on_tokens is not None and len(tokens) > start:
            request.on_tokens(tokens[start:])
            if request.cancelled():
                stop = "cancelled"

    while stop is None:
        if request.cancelled():
            stop = "cancelled"
            break
        cycle_start = len(tokens)
        primary = pending
        if primary is None:
            primary, _ = _sample_from_logits(logits[0], request.sampler, rng, token_counts=counts)
        fresh_primary = pending is None
        pending = None
        remaining = request.max_tokens - len(tokens) - int(fresh_primary)
        if remaining == 0 or primary in request.stop_token_ids:
            # The target already chose this terminal token. Final-state publication advances it once.
            if fresh_primary:
                emit(primary)
                publish_cycle(cycle_start)
            break
        round_depth = min(depth, remaining)
        draft_hidden, token = hidden, primary
        proposals = []
        reserve_member_cache(mtp_cache, round_depth, dense_capacity_step=step)
        for level in range(depth):
            if level >= round_depth:
                # Other requests may have room for more drafts. This member consumes no extra draw or history row.
                yield "draft", None, mtp_cache, None
                continue
            (draft_logits, draft_hidden), reads = yield (
                "draft",
                mx.array([[token]], mx.int32),
                mtp_cache,
                draft_hidden,
            )
            _advance(mtp_cache, 1, rewind=False)
            read = reads[-1] if reads else None
            if isinstance(read, SparseDistribution):
                distribution = read
                token = sample_from_distribution(read, rng)
            elif read is not None:
                token = read
                distribution = (
                    SparseDistribution.one_hot(token, draft_logits.shape[-1])
                    if request.sampler.temperature > 0
                    else None
                )
            else:
                token, distribution = _sample_draft_from_logits(
                    draft_logits[0, -1],
                    request.draft_sampler,
                    rng,
                    need_distribution=request.sampler.temperature > 0,
                )
            if proposal_ids is not None:
                token, distribution = _restore_proposal_ids(token, distribution, draft_logits.shape[-1], proposal_ids, full_vocab)
            proposals.append((token, distribution))
        ids = mx.array([[primary, *(t for t, _ in proposals)]], mx.int32)
        drafted_total += len(proposals)
        reserve_member_cache(cache, round_depth + 1, verify=True)
        cycles += 1
        (verify_logits, verify_hidden, captures), reads = yield "verify", ids, cache, None
        if fresh_primary:
            emit(primary)
        accepted = 0
        for i, (token, distribution) in enumerate(proposals):
            if stop is not None:
                break
            if request.sampler.temperature <= 0:
                chosen = reads[i] if reads else None
                if chosen is None:
                    chosen, _ = _sample_from_logits(verify_logits[0, i], request.sampler, rng, token_counts=counts)
                keep = token == chosen
            else:
                target_p = (
                    reads[i]
                    if reads
                    else _distribution_from_mlx_logits(verify_logits[0, i], request.sampler, token_counts=counts)
                )
                if lane.verify_strategy == "target_prefix":
                    chosen = sample_from_distribution(target_p, rng)
                    keep = chosen == token
                else:
                    decision = verify_one_token(target_p, distribution, token, rng)
                    keep, chosen = decision.accepted, decision.token_id
            emit(chosen)
            if not keep:
                rejected_total += 1
                pending = chosen
                break
            accepted += 1
        if accepted == round_depth and stop is None and not request.omit_speculative_bonus:
            bonus_read = reads[round_depth] if reads else None
            if isinstance(bonus_read, SparseDistribution):
                pending = sample_from_distribution(bonus_read, rng)
            elif bonus_read is not None:
                pending = bonus_read
            else:
                pending, _ = _sample_from_logits(verify_logits[0, round_depth], request.sampler, rng, token_counts=counts)
            emit(pending)
        publish_cycle(cycle_start)
        accepted_total += accepted
        keep = 1 + accepted
        _advance(cache, keep, rewind=accepted != round_depth)
        if accepted != round_depth:
            verify = lane.native_programs[0]
            if verify.tape:
                for index, capture in captures.items():
                    capture["gdn_meta"] = verify.recurrent_metadata[index]
            if not commit_captured_prefix(cache, captures, keep, round_depth + 1):
                raise RuntimeError("verify did not capture the accepted recurrent prefix")
        # Only the first draft cache row came from a target hidden state. Rebuild the
        # accepted suffix from the target verifier, never from speculative hidden rows.
        _advance(mtp_cache, 1 - round_depth, rewind=round_depth > 1)
        if accepted:
            reserve_member_cache(mtp_cache, accepted, dense_capacity_step=step)
            yield "append", ids[:, 1:keep], mtp_cache, verify_hidden[:, :accepted]
            _advance(mtp_cache, accepted, rewind=False)
        else:
            yield "append", None, mtp_cache, None
        logits, hidden = verify_logits[:, accepted], verify_hidden[:, accepted:keep]
        if stop is None and config is not None:
            repetition = _trim_repeated_suffix(tokens, config, long_cycle)
            if repetition is not None:
                del tokens[repetition.trim_start :]
                stop = "stop"

    ended = time.perf_counter()
    if request.on_terminal:
        request.on_terminal(stop, cycles)
    state = None
    if request.capture_final_state and stop != "cancelled" and repetition is None:
        state = final_state(
            lane,
            request,
            0,
            cache,
            mtp_cache,
            tokens,
            logits,
            hidden,
            stop,
            checkpoints,
        )
    return A3BMTPBatchStreamResult(
        request.request_id,
        tuple(tokens),
        stop,
        cycles,
        accepted_total,
        rejected_total,
        ended,
        repetition,
        state,
        drafted_tokens=drafted_total,
    )
