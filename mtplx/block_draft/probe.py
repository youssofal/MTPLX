"""How many tokens a block drafter would commit per round on a real target.

A measurement, not a serving lane: it runs eager, in the process that holds
the target, and answers the question that decides whether the lane is worth
building. One prompt is read once; each drafter then decodes from the same
state with exact chain acceptance at full block width. Because a narrower
verify of the same block accepts ``min(accepted, width - 1)`` drafts, one
full-width run gives tokens per round at every width.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import numpy as np

from ..attention_context import attention_phase, model_forward_kind
from ..cache_state import rollback_after_verify, snapshot_untrimmable_cache, snapshot_untrimmable_cache_lazy
from ..gdn_capture import commit_captured_prefix, forward_with_gdn_capture
from .chain import Sampler, accept_chain, draft_chain, target_rows
from .model import BlockDrafter, TargetHead

PREFILL_CHUNK = 2048

#: A verify forward over ``(block, cache)`` returning ``(logits, ..., captures)``.
VerifyForward = Callable[[mx.array, list[Any]], tuple]


class Phases:
    """Where one probe request's time goes, phase by phase.

    A probe of a long prompt runs for minutes inside the server. Each phase is
    logged as it ends, so the server log shows how far a request has got, and
    the totals travel with the result. ``deadline_s`` bounds the request: past
    it, ``expired`` is true and the probe returns what it has measured.
    """

    def __init__(self, label: str, deadline_s: float | None = None):
        self.label = label
        self.seconds: dict[str, float] = {}
        self._started = self._mark = time.perf_counter()
        self._deadline = None if deadline_s is None else self._started + float(deadline_s)

    def done(self, phase: str, detail: str = "") -> None:
        now = time.perf_counter()
        self.seconds[phase] = round(self.seconds.get(phase, 0.0) + now - self._mark, 3)
        print(
            f"[mtplx] {self.label}: {phase}{f' ({detail})' if detail else ''} {now - self._mark:.1f} s, "
            f"{now - self._started:.1f} s in all",
            flush=True,
        )
        self._mark = now

    def share_left(self, parts: int) -> float | None:
        """An even share of what is left before the deadline, as a ``perf_counter`` deadline."""

        if self._deadline is None:
            return None
        now = time.perf_counter()
        return now + max(0.0, self._deadline - now) / max(parts, 1)

    @property
    def expired(self) -> bool:
        return self._deadline is not None and time.perf_counter() > self._deadline


def product_cache_layout(runtime: Any, prompt_tokens: int) -> tuple[Callable[[], list[Any]], Callable[[list[Any]], Any]]:
    """The cache the product reads a prompt of this length into, and the step that lays it out for decoding.

    The product reads a prompt into a contiguous cache with the paged attention
    routes off, then installs its decode layout (``generation._prefill``); both
    depend on the prompt's length, which a request publishes before its read.
    A read into the decode layout itself is far slower at long context (an 88K
    read through it outran a 14-minute window cell on the 27B).
    """

    import os

    from .. import generation

    os.environ["MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"] = str(int(prompt_tokens))
    return (
        lambda: generation._make_target_prefill_cache(runtime),
        lambda cache: generation._maybe_repage_target_prefill_cache(runtime, cache),
    )


class TargetSession:
    """One conversation on the target: read a prompt, then verify and commit blocks.

    Every forward runs in the attention phase the product's own loop uses for
    it, so each takes the same kernels and routes it would there. This class
    serves the hybrid trunks the MTP patch wraps (the Qwen 3.5 to 3.8 dense
    models and the 35B-A3B); ``WidenedTargetSession`` serves Flash-Next.
    ``finish_prefill`` runs on the cache once the prompt is read: the
    product's switch to its decode layout (``product_cache_layout``).
    """

    def __init__(
        self,
        text_model: Any,
        make_cache: Callable[[], list[Any]],
        finish_prefill: Callable[[list[Any]], Any] | None = None,
    ):
        self.model = text_model
        self.cache = make_cache()
        self.length = 0
        self._pending: tuple[Any, int] | None = None
        self._finish_prefill = finish_prefill

    def _rows(self, tap: mx.array, layer_idx: int | None = None) -> mx.array:
        """One layer's output as a drafter reads it, ``[1, rows, hidden]``."""

        del layer_idx
        return tap

    def _verify_forward(self, ids: mx.array, taps: dict[int, Any]) -> tuple[mx.array, Any]:
        """The family's verify forward: logits, and what its commit needs."""

        with attention_phase("decode_verify"), model_forward_kind("target_verify"):
            return forward_with_gdn_capture(self.model, ids, cache=self.cache, taps=taps)

    def _commit(self, pending: Any, keep: int, verified: int) -> bool:
        return commit_captured_prefix(self.cache, pending, keep, verified)

    def _make_tap_dict(self, layers: Sequence[int]) -> dict[Any, Any]:
        return dict.fromkeys(layers)

    def prefill(
        self, prompt_ids: Sequence[int], layers: Sequence[int], tail: int
    ) -> tuple[mx.array, dict[int, mx.array]]:
        """Read the prompt; return its last row's logits and each tap layer's last ``tail`` rows."""

        total = len(prompt_ids)
        tap_from = max(0, total - max(0, int(tail)))
        tails: dict[int, list[mx.array]] = {layer: [] for layer in layers}
        logits = None
        for start in range(0, total, PREFILL_CHUNK):
            end = min(total, start + PREFILL_CHUNK)
            last = end == total
            taps = self._make_tap_dict(layers) if (layers and end > tap_from) else None
            with attention_phase("prefill"):
                chunk_logits = self.model(
                    mx.array([list(prompt_ids[start:end])], dtype=mx.int32),
                    cache=self.cache,
                    emit_logits=last,
                    logits_keep=1,
                    taps=taps,
                )
            if last:
                logits = chunk_logits
            fresh = []
            slice_from = max(0, tap_from - start)
            if taps is not None:
                for layer in layers:
                    tap = taps.get(layer)
                    if tap is not None:
                        tails[layer].append(self._rows(tap[:, slice_from:, :], layer)[0])
                        fresh.append(tails[layer][-1])
            mx.eval([entry.state for entry in self.cache], fresh, logits if last else [])
            mx.clear_cache()
        if self._finish_prefill is not None:
            self._finish_prefill(self.cache)
        self.length = total
        return logits[0, -1], {layer: mx.concatenate(rows, axis=0) for layer, rows in tails.items() if rows}

    def verify(self, block: Sequence[int], layers: Sequence[int]) -> tuple[mx.array, mx.array]:
        """Run the target over ``block``; return per-row logits and the taps of ``layers``,
        concatenated in that order. ``commit`` must follow."""

        taps = self._make_tap_dict(layers)
        logits, pending = self._verify_forward(mx.array([list(block)], dtype=mx.int32), taps)
        joined = mx.concatenate([self._rows(taps[layer], layer)[0] for layer in layers], axis=-1)
        mx.eval(logits, joined)
        self._pending = (pending, len(block))
        return logits[0], joined

    def commit(self, keep: int) -> None:
        """Keep the first ``keep`` verified rows of the last block."""

        pending, verified = self._pending
        self._pending = None
        if not self._commit(pending, keep, verified):
            raise RuntimeError(f"the target cache could not commit {keep} of {verified} verified rows")
        self.length += keep
        mx.eval([entry.state for entry in self.cache])

    def checkpoint(self) -> tuple[Any, int]:
        return snapshot_untrimmable_cache(self.cache), self.length

    def rewind(self, checkpoint: tuple[Any, int]) -> None:
        snapshot, length = checkpoint
        rollback_after_verify(self.cache, snapshot, self.length - length)
        self.length = length

    def timed_verify(self, forward: VerifyForward, block: Sequence[int], checkpoint: tuple[Any, int]) -> float:
        """Seconds for one verify forward over ``block`` (logits evaluated); then rewind."""

        started = time.perf_counter()
        with attention_phase("decode_verify"), model_forward_kind("target_verify"):
            logits = forward(mx.array([list(block)], dtype=mx.int32), self.cache)[0]
            mx.eval(logits)
        elapsed = time.perf_counter() - started
        self.length += len(block)
        self.rewind(checkpoint)
        return elapsed


def reduce_widened_tap(
    inner: Any,
    layer_idx: int | None,
    tap: mx.array,
    *,
    hidden_size: int | None = None,
    mode: str = "next_attn_hc",
) -> mx.array:
    """Reduce a widened hyper-connection tap to ``[..., hidden]``.

    Default ``mode="next_attn_hc"`` reads the next layer's hyper-connection
    mixer input (``layers[layer_idx + 1].attn_hyper_connection(tap)[0]``, or
    ``inner.hyper_connection_mixer(tap)`` on the terminal layer). Optional
    ``mode="stream_mean"`` averages across the widened streams strictly for
    explicit ablation.

    1. If ``tap`` already has trailing width ``hidden_size`` (e.g. a
       pre-reduced verify hook returning ``mixed_a`` directly), return it
       unchanged.
    2. For a widened tap ``[..., hc_count * hidden]`` at layer ``layer_idx``
       with ``layer_idx + 1 < len(inner.layers)``, project through
       ``inner.layers[layer_idx + 1].attn_hyper_connection(tap)[0]`` (the
       mixed hidden input entering layer ``layer_idx + 1``).
    3. For the terminal layer (``layer_idx + 1 == len(inner.layers)`` or when
       ``layer_idx`` is omitted), project through ``inner.hyper_connection_mixer(tap)``.
    """

    h_dim = (
        int(hidden_size)
        if hidden_size is not None
        else int(getattr(getattr(inner, "args", None), "hidden_size", 0) or 0)
    )
    if h_dim > 0 and int(tap.shape[-1]) == h_dim:
        return tap
    if mode == "stream_mean" and h_dim > 0 and int(tap.shape[-1]) % h_dim == 0:
        hc = int(tap.shape[-1]) // h_dim
        lead = tap.shape[:-1]
        return mx.mean(tap.reshape(*lead, hc, h_dim).astype(mx.float32), axis=-2).astype(tap.dtype)
    layers = getattr(inner, "layers", ())
    if layer_idx is not None:
        next_idx = int(layer_idx) + 1
        if 0 <= next_idx < len(layers):
            mixed = layers[next_idx].attn_hyper_connection(tap)
            return mixed[0] if isinstance(mixed, tuple) else mixed
    mixed = inner.hyper_connection_mixer(tap)
    return mixed[0] if isinstance(mixed, tuple) else mixed


class WidenedTargetSession(TargetSession):
    """The same conversation on a trunk with widened residual streams (Flash-Next).

    Each layer's output carries ``hc_count`` streams side by side; a drafter
    reads the mixed hidden representation entering the next layer
    (``next_attn_hc`` = ``layers[idx + 1].attn_hyper_connection(tap)[0]``, or
    ``hyper_connection_mixer(tap)`` on the final layer; already-reduced
    ``[..., hidden]`` taps pass straight through). A verify runs under the
    family's capture scope and commits through its own replay
    (``commit_verified_window``), as the product's block rounds on this family do.
    """

    def _make_tap_dict(self, layers: Sequence[int]) -> dict[Any, Any]:
        return {**dict.fromkeys(layers), "_reduced": True}

    def _rows(self, tap: mx.array, layer_idx: int | None = None) -> mx.array:
        return reduce_widened_tap(
            self.model.model,
            layer_idx,
            tap,
            hidden_size=int(self.model.args.hidden_size),
        )

    def _verify_forward(self, ids: mx.array, taps: dict[int, Any]) -> tuple[mx.array, Any]:
        from ..models.qwen4_exp import verify_capture_scope

        before = snapshot_untrimmable_cache_lazy(self.cache)
        with model_forward_kind("target_verify"), verify_capture_scope():
            logits = self.model(ids, cache=self.cache, taps=taps)
        return logits, before.states

    def _commit(self, pending: Any, keep: int, verified: int) -> bool:
        return self.model.model.commit_verified_window(
            self.cache, pending, keep_tokens=keep, verified_tokens=verified
        )


def session_for(
    text_model: Any,
    make_cache: Callable[[], list[Any]],
    finish_prefill: Callable[[list[Any]], Any] | None = None,
) -> TargetSession:
    """A session of the kind this target's trunk needs."""

    widened = int(getattr(getattr(text_model, "args", None), "hc_count", 1) or 1) > 1
    return (WidenedTargetSession if widened else TargetSession)(text_model, make_cache, finish_prefill)


@dataclass
class RoundLog:
    """One drafter's rounds on one prompt."""

    drafts_per_block: int
    #: Every committed token, in order (the anchor of each round, then its accepted drafts).
    tokens: list[int] = field(default_factory=list)
    accepted: list[int] = field(default_factory=list)
    #: Expected tokens at each verify width given the drafted chain (the
    #: acceptance coins integrated out): lower variance than ``accepted``.
    expected_by_width: list[list[float]] = field(default_factory=list)
    propose_s: float = 0.0
    verify_s: float = 0.0
    committed: int = 0
    stopped: bool = False
    #: The request's deadline ended decoding before ``max_new_tokens``.
    truncated: bool = False

    def add(self, accepted: int, accept_probabilities: Sequence[float]) -> None:
        self.accepted.append(int(accepted))
        survival = np.cumprod(np.asarray(accept_probabilities, dtype=np.float64))
        self.expected_by_width.append([1.0 + float(survival[: width - 1].sum()) for width in self.widths])

    @property
    def widths(self) -> range:
        return range(1, self.drafts_per_block + 2)

    def summary(self) -> dict[str, Any]:
        accepted = np.asarray(self.accepted, dtype=np.int64)
        rounds = int(accepted.size)
        realized = {
            str(width): round(float(np.mean(np.minimum(accepted, width - 1) + 1)), 4) for width in self.widths
        } if rounds else {}
        expected = np.asarray(self.expected_by_width, dtype=np.float64)
        return {
            "rounds": rounds,
            "committed_tokens": self.committed,
            "stopped_at_eos": self.stopped,
            "truncated_at_deadline": self.truncated,
            "accepted_histogram": np.bincount(accepted, minlength=self.drafts_per_block + 1).tolist()
            if rounds
            else [],
            "tokens_per_round_by_width": realized,
            "expected_tokens_per_round_by_width": {
                str(width): round(float(expected[:, i].mean()), 4) for i, width in enumerate(self.widths)
            }
            if rounds
            else {},
            "propose_ms_per_round": round(1000 * self.propose_s / max(rounds, 1), 3),
            "verify_ms_per_round": round(1000 * self.verify_s / max(rounds, 1), 3),
        }


def decode_rounds(
    session: TargetSession,
    drafter: BlockDrafter,
    head: TargetHead,
    *,
    prompt_taps: dict[int, mx.array],
    first_token: int,
    sampler: Sampler,
    max_new_tokens: int,
    stop_ids: frozenset[int],
    rng: np.random.Generator,
    context_positions: int | None = None,
    deadline: float | None = None,
) -> RoundLog:
    """Decode from the session's current state with ``drafter`` proposing every block.

    The drafter starts from the prompt's last positions, as many as its window
    holds, or ``context_positions`` when fewer are given: what a drafter gets
    when only a short tail of the conversation's hidden states is at hand.
    Decoding ends early, marked ``truncated``, once ``time.perf_counter()``
    passes ``deadline``.
    """

    spec = drafter.spec
    log = RoundLog(drafts_per_block=spec.drafts_per_block)
    held = mx.concatenate([prompt_taps[layer] for layer in spec.tap_layers], axis=-1)
    window = min(spec.context_window or int(held.shape[0]), int(held.shape[0]), context_positions or int(held.shape[0]))
    ring = drafter.new_ring()
    drafter.observe(ring, held[-window:], session.length - window)
    anchor = first_token
    while log.committed < max_new_tokens and not log.stopped:
        if deadline is not None and time.perf_counter() > deadline:
            log.truncated = True
            break
        started = time.perf_counter()
        proposal = drafter.propose(ring, anchor, head, candidates=sampler.top_k)
        drafts, q_rows = draft_chain(proposal, sampler, rng)
        log.propose_s += time.perf_counter() - started

        started = time.perf_counter()
        block = [anchor, *drafts]
        position = session.length
        logits, taps = session.verify(block, spec.tap_layers)
        outcome = accept_chain(drafts, q_rows, target_rows(logits, sampler), rng)
        keep = outcome.accepted + 1
        session.commit(keep)
        drafter.observe(ring, taps[:keep], position)
        log.verify_s += time.perf_counter() - started

        log.add(outcome.accepted, outcome.accept_probabilities)
        log.tokens.extend(block[:keep])
        log.committed += keep
        log.stopped = any(token in stop_ids for token in block[1:keep]) or outcome.next_token in stop_ids
        anchor = outcome.next_token
    return log


def measure(
    text_model: Any,
    make_cache: Callable[[], list[Any]],
    drafters: Sequence[BlockDrafter],
    prompt_ids: Sequence[int],
    *,
    sampler: Sampler,
    max_new_tokens: int,
    seed: int,
    stop_ids: frozenset[int],
    context_positions: int | None = None,
    deadline_s: float | None = None,
    finish_prefill: Callable[[list[Any]], Any] | None = None,
) -> dict[str, Any]:
    """Tokens per round for each drafter on ``prompt_ids``, all from one read of the prompt.

    With ``deadline_s``, what is left of it after the read is shared evenly
    between the drafters; a drafter that runs out is marked truncated.
    ``make_cache`` and ``finish_prefill`` are the product's layout on a real
    runtime (``product_cache_layout``).
    """

    clock = Phases("block drafter probe", deadline_s)
    head = TargetHead(text_model)
    inner = text_model.model
    for drafter in drafters:
        drafter.spec.check_target(
            hidden_size=int(head.embed(mx.array([[0]])).shape[-1]),
            num_layers=len(inner.layers),
            vocab_size=int(inner.embed_tokens.weight.shape[0]),
        )
    tap_layers = sorted({layer for d in drafters for layer in d.spec.tap_layers})
    windows = [d.spec.context_window for d in drafters]
    tap_tail = len(prompt_ids) if any(w is None for w in windows) else max(windows)

    session = session_for(text_model, make_cache, finish_prefill)
    last_logits, prompt_taps = session.prefill(prompt_ids, tap_layers, tap_tail)
    clock.done("prefill", f"{len(prompt_ids)} tokens")
    start = session.checkpoint()
    first_row = target_rows(last_logits[None], sampler)[0]

    results = []
    for index, drafter in enumerate(drafters):
        if index:  # every drafter starts from the state right after the prompt
            session.rewind(start)
            mx.clear_cache()
        rng = np.random.default_rng(seed + index)
        first_token = int(rng.choice(first_row.token_ids, p=first_row.probs))
        log = decode_rounds(
            session,
            drafter,
            head,
            prompt_taps=prompt_taps,
            first_token=first_token,
            sampler=sampler,
            max_new_tokens=max_new_tokens,
            stop_ids=stop_ids,
            rng=rng,
            context_positions=context_positions,
            deadline=clock.share_left(len(drafters) - index),
        )
        clock.done(f"drafter {index}", f"{log.committed} tokens in {len(log.accepted)} rounds")
        results.append({"head": drafter.spec.head.value, "block_size": drafter.spec.block_size, **log.summary()})
    return {
        "prompt_tokens": len(prompt_ids),
        "context_positions": context_positions,
        "prefill_s": clock.seconds["prefill"],
        "phases_s": clock.seconds,
        "sampler": {"temperature": sampler.temperature, "top_p": sampler.top_p, "top_k": sampler.top_k},
        "drafters": results,
    }


def time_verify_widths(
    runtime: Any,
    prompt_ids: Sequence[int],
    *,
    widths: Sequence[int],
    rounds: int,
    routes: Sequence[str] = ("eager", "compiled"),
    deadline_s: float | None = None,
) -> dict[str, Any]:
    """What one verify forward costs at each width, at this prompt's context.

    Up to two routes, from one read of the prompt: the eager capture forward,
    and the compiled verify bank the product's MTP round uses (built here with
    room for the widest width). Widths are interleaved and the starting width
    rotates every round, so a clock that drifts moves every width alike. The
    rows are the prompt's own last tokens: the cost does not depend on them.
    The bank may decline a width and run it eager; each width reports the
    route every timed call took, so a declined width is never read as compiled.
    Each width's first, untimed call (where a compile or a cache promotion
    lands) is reported on its own. With ``deadline_s``, timing stops once it
    has passed, after the round in progress, and the report says so. The
    prompt is read, and the verifies run, in the product's own cache layouts.
    """

    from ..graphbank import CompiledVerifyBank

    clock = Phases("verify width probe", deadline_s)
    text_model = getattr(runtime.model, "language_model", runtime.model)
    session = TargetSession(text_model, *product_cache_layout(runtime, len(prompt_ids)))
    session.prefill(prompt_ids, (), tail=0)
    clock.done("prefill", f"{len(prompt_ids)} tokens")
    start = session.checkpoint()
    filler = list(prompt_ids[-max(widths) :])

    def eager(block: mx.array, cache: list[Any]) -> tuple:
        return forward_with_gdn_capture(text_model, block, cache=cache)

    bank = CompiledVerifyBank(runtime, max_verify_len=max(widths), request_max_tokens=max(widths))

    def compiled(block: mx.array, cache: list[Any]) -> tuple:
        return bank.forward_ar_capture(block, cache=cache, return_hidden=True, committed_count=session.length)

    report: dict[str, Any] = {"prompt_tokens": len(prompt_ids), "rounds": rounds, "first_use_ms": {}, "rounds_done": {}}
    for name in routes:
        if clock.expired:
            report["rounds_done"][name] = 0
            continue
        forward = {"eager": eager, "compiled": compiled}[name]
        report["first_use_ms"][name] = {
            str(width): round(1000 * session.timed_verify(forward, filler[:width], start), 3) for width in widths
        }
        clock.done(f"{name} first use", _widths_line(report["first_use_ms"][name]))
        samples: dict[int, list[float]] = {width: [] for width in widths}
        taken: dict[int, Counter] = {width: Counter() for width in widths}
        done = 0
        while done < rounds and not clock.expired:
            shift = done % len(widths)
            for width in [*widths[shift:], *widths[:shift]]:
                samples[width].append(session.timed_verify(forward, filler[:width], start))
                taken[width][bank.last_dispatch_route() if forward is compiled else "eager"] += 1
            done += 1
        report["rounds_done"][name] = done
        clock.done(f"{name} timed", f"{done} rounds")
        report[name] = {
            str(width): {
                "median_ms": round(1000 * float(np.median(values)), 3),
                "p10_ms": round(1000 * float(np.percentile(values, 10)), 3),
                "p90_ms": round(1000 * float(np.percentile(values, 90)), 3),
                "routes": dict(taken[width]),
            }
            for width, values in samples.items()
            if values
        }
    report["truncated_at_deadline"] = any(done < rounds for done in report["rounds_done"].values())
    report["phases_s"] = clock.seconds
    report["compiled_bank"] = {
        key: bank.stats.get(key) for key in ("calls", "compiled_calls", "fallback_calls", "fallback_reasons", "traces")
    }
    mx.clear_cache()
    return report


def _widths_line(ms_by_width: dict[str, float]) -> str:
    """``{"4": 51.2, ...}`` as ``w4 51.2 ms, ...``, for a log line."""

    return ", ".join(f"w{width} {ms:.1f} ms" for width, ms in ms_by_width.items())
