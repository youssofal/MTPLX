"""An answer replayed through the MTP draft head with the right tokens (a diagnostic).

One question, asked of a real answer: does the live draft chain feed the head
what teacher forcing feeds it, and which input contract does the head answer
best? Armed only by ``MTPLX_DRAFT_REPLAY_DIR=<folder>``. Unset, the hooks cost
one global read per request and per draft step.

While the answer is generated, every draft step that goes through
``MTPLXRuntime.draft_mtp`` records what the head was fed: the hidden row, the
token, the head's cache length before the step and the explicit rotary
offset. When the answer is done the prompt and the answer are read again from
fresh caches, and at the live run's round starts the head's chain runs with
the right tokens. One JSON report per answer lands in the folder:

* ``live``: acceptance by step, cumulative (share of all rounds) and
  conditional (share of the rounds that reached the step);
* ``teacher_forced``: for each input contract the head could have been trained
  on, the mean overlap of the draft and target distributions by step (the
  expected acceptance of exact rejection sampling), the target probability of
  the head's argmax (greedy drafts), and the expected acceptance of match
  verification, which keeps a sampled draft only when it equals the target's
  own sample;
* ``inputs``: on rounds whose earlier drafts were accepted the two chains must
  be fed the same things. The relative difference of every fed hidden row,
  the tokens and offsets, and the first step at which the chains part.

A round start ``c`` is the position of the trunk hidden the round's first step
is fed. Step ``k`` of that round is fed token ``c + k`` and predicts token
``c + k + 1``, whose target distribution is the trunk's row ``c + k``.

Fixed sequences (``MTPLX_DRAFT_REPLAY_FIXED=<file>``, beside the folder): a
JSON-lines file of ``{"id", "token_ids", "answer_start"}``. A request whose
prompt is exactly one of them (``/v1/completions`` with its token ids) is
replayed as that sequence instead of its own answer: the tokens before
``answer_start`` are the prompt, the rest the answer, teacher-forced through
the runtime's own contract only, with each round start's overlap kept. Every
pack and draft head then scores the same text, so acceptance by step pairs
across them position by position, with no sampling noise between arms.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import mlx.core as mx
import numpy as np

ENV = "MTPLX_DRAFT_REPLAY_DIR"
#: The fixed sequences' file (see the module docstring); read only when armed.
FIXED_ENV = "MTPLX_DRAFT_REPLAY_FIXED"
#: Round starts replayed per answer, spread evenly over it.
MAX_ROUNDS = 600
#: "1": every teacher-forced step is a one-row draft step on a copy of the
#: history with room for the round's rows, as a live round runs it (step 1
#: included, which the batched pass otherwise scores), so a change to the
#: one-row step's arithmetic (the draft program's capacity view, K12) is what
#: gets scored. Round starts are then spread over at most ``ONE_ROW_ROUNDS``,
#: and only fixed sequences are replayed (an arm's other requests run as they
#: would, with no replay after them).
ONE_ROW_ENV = "MTPLX_DRAFT_REPLAY_ONE_ROW"
ONE_ROW_ROUNDS = 240
#: Rows a one-row replay's history copy is rounded up to (the draft program's
#: growth step, so the replayed step meets the capacity a live one does).
ONE_ROW_CAPACITY_STEP = 4096
#: Rows the trunk and the head read at once.
CHUNK_ROWS = 256
#: The relative distance (norm of the difference over the norm) of a fed
#: hidden row from its teacher-forced twin past which a row is counted as far.
#: Two kernel paths over the same tokens (a 4-row verify, a 256-row read) round
#: differently, and on a mixture of experts a near tie in the router can then
#: send one token to another expert, which moves that row by tens of percent.
#: The wrong norm, row, position or token moves every row by order one. So the
#: verdict is read from the median of a step's rows, and the share of far rows
#: is reported beside it.
DIFFERENT_INPUT = 0.1
#: Rows a step needs before its median says anything (a deep step is reached
#: only by rounds that kept every draft before it).
VERDICT_ROWS = 8


@dataclass
class _Step:
    depth: int | None
    offset: int
    position: int | None
    token: int
    hidden: np.ndarray


@dataclass
class _Answer:
    prompt_tokens: int
    sampler: Any
    draft_sampler: Any
    depth: int
    steps: list[_Step] = field(default_factory=list)


@dataclass(frozen=True)
class _Contract:
    """What the head is fed: the trunk hidden of its first step (``base``), its
    own hidden for the next step (``recursion``), and the rotary position of a
    deeper step (``next``: the round start plus the step minus one; ``round``:
    the round start, as when every step of a sequence trains at its own index)."""

    base: str
    recursion: str
    positions: str = "next"


_answer: _Answer | None = None
#: The fixed sequences by the digest of their tokens, with the file they came
#: from (read once per process and per file).
_fixed: tuple[str, dict[str, dict]] | None = None


def armed() -> bool:
    return bool(os.environ.get(ENV, "").strip())


def _sequence_key(token_ids: Iterable[int]) -> str:
    import hashlib

    return hashlib.sha256(np.asarray([int(t) for t in token_ids], dtype=np.int64).tobytes()).hexdigest()


def _fixed_entry(prompt_ids: list[int]) -> dict | None:
    """The fixed sequence this prompt is, or None (and None when no file is set)."""

    global _fixed
    path = os.environ.get(FIXED_ENV, "").strip()
    if not path:
        return None
    if _fixed is None or _fixed[0] != path:
        entries = {}
        for line in Path(path).read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                entries[_sequence_key(entry["token_ids"])] = entry
        _fixed = (path, entries)
    return _fixed[1].get(_sequence_key(prompt_ids))


def begin(prompt_ids: list[int], *, sampler: Any, draft_sampler: Any, depth: int) -> None:
    """Start recording a request's draft steps (no-op unless armed)."""

    global _answer
    _answer = _Answer(len(prompt_ids), sampler, draft_sampler, int(depth)) if armed() else None


def recording() -> bool:
    return _answer is not None


def cache_length(mtp_cache: Any) -> int:
    return int(getattr(mtp_cache[0], "offset", 0)) if mtp_cache else 0


def record(hidden_states, next_token_ids, *, offset: int, position: int | None, depth: int | None) -> None:
    """One live draft step: what the head was fed. Single-token steps only."""

    if _answer is None or next_token_ids.size != 1:
        return
    _answer.steps.append(
        _Step(
            depth=None if depth is None else int(depth),
            offset=int(offset),
            position=None if position is None else int(position),
            token=int(next_token_ids.reshape(-1)[0].item()),
            hidden=np.array(hidden_states[0, -1].astype(mx.float32)),
        )
    )


def finish(rt: Any, prompt_ids: list[int], tokens: list[int], events: list[dict]) -> None:
    """Replay the finished answer and write its report (no-op unless armed)."""

    global _answer
    answer, _answer = _answer, None
    if answer is None:
        return
    started = time.perf_counter()
    entry = None
    try:
        entry = _fixed_entry(list(prompt_ids))
        if entry is None and _one_row():
            # The one-row mode scores fixed sequences only: the arm's other
            # requests are measured as they run, not replayed after.
            return
        if entry is not None:
            # The request carried a fixed sequence: replay it, not the token
            # or two the request itself generated.
            start = int(entry["answer_start"])
            sequence = list(prompt_ids)
            fixed = _Answer(start, answer.sampler, answer.draft_sampler, answer.depth)
            report = _replay(rt, fixed, sequence[:start], sequence[start:], [], contracts=("runtime",))
            report["fixed"] = {"id": entry.get("id"), "kind": entry.get("kind"), "answer_start": start}
        else:
            report = _replay(rt, answer, list(prompt_ids), list(tokens), events)
    except Exception as exc:  # noqa: BLE001 - the diagnostic's failure is reported, the answer stands
        report = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    report["replay_s"] = round(time.perf_counter() - started, 2)
    folder = Path(os.environ[ENV])
    folder.mkdir(parents=True, exist_ok=True)
    if entry is not None:
        path = folder / f"fixed-{entry.get('id')}-{os.getpid()}.json"
    else:
        path = folder / f"replay-{time.strftime('%H%M%S')}-{os.getpid()}-{len(tokens)}.json"
    path.write_text(json.dumps(report, indent=1))
    mx.clear_cache()
    print(f"[draft-replay] {path}", flush=True)


# --- the live rounds --------------------------------------------------------


@dataclass
class _LiveRound:
    start: int
    fed: list[_Step]
    drafts: list[int]
    accepted: int


def _live_rounds(answer: _Answer, events: list[dict], sequence: list[int]) -> tuple[list[_LiveRound], dict]:
    """The recorded steps grouped into rounds and joined, in order, with the
    rounds' own events (their drafted tokens and how many were kept)."""

    groups: list[list[_Step]] = []
    for step in answer.steps:
        new_round = step.depth == 1 or not groups or step.offset != groups[-1][-1].offset + 1
        if new_round:
            groups.append([step])
        else:
            groups[-1].append(step)
    # A round whose first draft came from the context (prompt lookup) has no
    # first head step: its steps, if any, and its event are left out.
    groups = [g for g in groups if g[0].depth in (None, 1)]
    drafted_events = [e for e in events if e.get("drafts") and not e.get("context_copy")]
    rounds: list[_LiveRound] = []
    misaligned = 0
    for steps, event in zip(groups, drafted_events):
        drafts = [int(d["token"]) for d in event["drafts"]]
        start = steps[0].offset
        aligned = (
            len(drafts) == len(steps)
            and [s.token for s in steps[1:]] == drafts[:-1]
            and start + 1 < len(sequence)
            and steps[0].token == sequence[start + 1]
        )
        if not aligned:
            misaligned += 1
            continue
        rounds.append(_LiveRound(start, steps, drafts, int(event.get("accepted_depths") or 0)))
    return rounds, {
        "steps_recorded": len(answer.steps),
        "rounds_recorded": len(groups),
        "rounds_with_drafts_in_events": len(drafted_events),
        "rounds_aligned": len(rounds),
        "rounds_misaligned": misaligned,
    }


def _live_acceptance(rounds: list[_LiveRound], sequence: list[int]) -> dict:
    """Acceptance by step as the verify decided it (``accepted_depths``), and as
    the committed tokens show it (a kept draft is the next committed token)."""

    depth = max((len(r.drafts) for r in rounds), default=0)
    kept = [sum(r.accepted > k for r in rounds) for k in range(depth)]
    kept_by_tokens = [0] * depth
    for r in rounds:
        for k, token in enumerate(r.drafts):
            if r.start + k + 2 >= len(sequence) or sequence[r.start + k + 2] != token:
                break
            kept_by_tokens[k] += 1
    # Step k is reached by the rounds that kept the k - 1 drafts before it.
    reached = [len(rounds)] + kept[:-1]
    return {
        "rounds": len(rounds),
        "accepted_by_step": kept,
        "accepted_by_step_from_tokens": kept_by_tokens,
        "cumulative": [round(n / max(1, len(rounds)), 4) for n in kept],
        "conditional": [round(n / r, 4) if r else None for n, r in zip(kept, reached)],
    }


# --- the teacher-forced chains ----------------------------------------------


@dataclass
class _Trunk:
    """Every trunk hidden row of the sequence (before and after the final norm)
    and the target distributions of the rows the answer was sampled from."""

    pre: mx.array
    post: mx.array
    targets: dict[int, Any]


def _text_model(rt: Any) -> Any:
    return getattr(rt.model, "language_model", rt.model)


def _distributions(logits_rows: mx.array, config: Any) -> list[Any]:
    """The product's own sampled distribution of each row (a point mass on the
    argmax under a greedy config)."""

    from .fast_sampling import sparse_distributions_from_mlx_logits
    from .sampling import SparseDistribution

    rows = logits_rows.reshape(-1, logits_rows.shape[-1])
    sampled = sparse_distributions_from_mlx_logits(rows, config)
    if sampled is not None:
        return list(sampled)
    vocab = int(rows.shape[-1])
    return [SparseDistribution.one_hot(int(i), vocab) for i in np.array(mx.argmax(rows, axis=-1))]


def _read_trunk(rt: Any, sequence: list[int], rows: range, sampler: Any) -> _Trunk:
    from .attention_context import attention_phase

    final_norm = _text_model(rt).model.norm
    cache = rt.model.make_cache()
    pre_parts, targets = [], {}
    for start in range(0, len(sequence), CHUNK_ROWS):
        end = min(len(sequence), start + CHUNK_ROWS)
        with attention_phase("prefill"):
            logits, pre = rt.forward_ar(
                mx.array([sequence[start:end]]), cache=cache, return_hidden=True, hidden_variant="pre_norm"
            )
        wanted = [row for row in range(start, end) if row in rows]
        if wanted:
            local = mx.array([row - start for row in wanted])
            targets.update(zip(wanted, _distributions(logits[0][local], sampler)))
        mx.eval(pre)
        pre_parts.append(pre)
    pre = mx.concatenate(pre_parts, axis=1)
    post = final_norm(pre)
    mx.eval(post)
    return _Trunk(pre, post, targets)


def _prefix_view(mtp_cache: list[Any], length: int) -> list[Any]:
    """The head's cache as a round starting at ``length - 1`` finds it: the
    history and that round's first step, nothing after."""

    from mlx_lm.models.cache import KVCache

    views = []
    for entry in mtp_cache:
        view = KVCache()
        view.state = (entry.keys[..., :length, :], entry.values[..., :length, :])
        views.append(view)
    return views


def _one_row() -> bool:
    return os.environ.get(ONE_ROW_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def one_row() -> bool:
    """The one-row mode (``ONE_ROW_ENV``): only fixed sequences are replayed,
    so a live step need not go through ``MTPLXRuntime.draft_mtp`` to be
    recorded (the draft program may serve it)."""

    return _one_row()


def _room_view(mtp_cache: list[Any], length: int, rows: int) -> list[Any]:
    """The head's history before a round starting at ``length``: its first
    ``length`` rows copied into buffers with room for the round's ``rows``,
    rounded up to ``ONE_ROW_CAPACITY_STEP`` rows (a live history's shape)."""

    from mlx_lm.models.cache import KVCache

    step = ONE_ROW_CAPACITY_STEP
    capacity = ((length + rows + step - 1) // step) * step
    views = []
    for entry in mtp_cache:
        keys, values = entry.keys, entry.values
        pad_k = mx.zeros((*keys.shape[:2], capacity - length, keys.shape[3]), dtype=keys.dtype)
        pad_v = mx.zeros((*values.shape[:2], capacity - length, values.shape[3]), dtype=values.dtype)
        view = KVCache()
        view.keys = mx.concatenate([keys[..., :length, :], pad_k], axis=2)
        view.values = mx.concatenate([values[..., :length, :], pad_v], axis=2)
        view.offset = int(length)
        view.step = step
        views.append(view)
    return views


def _overlap(p: Any, q: Any) -> float:
    shared, p_at, q_at = np.intersect1d(p.token_ids, q.token_ids, return_indices=True)
    return float(np.minimum(p.probs[p_at], q.probs[q_at]).sum()) if shared.size else 0.0


def _match(p: Any, q: Any) -> float:
    shared, p_at, q_at = np.intersect1d(p.token_ids, q.token_ids, return_indices=True)
    return float((p.probs[p_at] * q.probs[q_at]).sum()) if shared.size else 0.0


@dataclass
class _Chain:
    """One contract's teacher-forced acceptance by step, and the hidden rows it
    fed each step at each round start (kept for the runtime's own contract)."""

    overlap: list[list[float]]
    greedy: list[list[float]]
    match: list[list[float]]
    fed: dict[tuple[int, int], np.ndarray]
    #: The round start of each overlap value, by step (for pairing two arms
    #: that replayed the same sequence).
    starts: list[list[int]] = field(default_factory=list)

    def summary(self, *, per_start: bool = False) -> dict:
        def means(rows: list[list[float]]) -> list[float | None]:
            return [round(float(np.mean(r)), 4) if r else None for r in rows]

        out = {
            "rounds": len(self.overlap[0]) if self.overlap else 0,
            "overlap": means(self.overlap),
            "greedy": means(self.greedy),
            "match": means(self.match),
        }
        if per_start:
            out["per_start"] = {
                "starts": self.starts,
                "overlap": [[round(v, 5) for v in row] for row in self.overlap],
            }
        return out


def _teacher_forced(
    rt: Any,
    trunk: _Trunk,
    sequence: list[int],
    starts: list[int],
    contract: _Contract,
    depth: int,
    draft_sampler: Any,
    *,
    keep_fed: bool,
) -> _Chain:
    base = trunk.post if contract.base == "post_norm" else trunk.pre
    chain = _Chain(
        [[] for _ in range(depth)], [[] for _ in range(depth)], [[] for _ in range(depth)], {},
        [[] for _ in range(depth)],
    )
    wanted = set(starts)

    def score(step: int, start: int, logits_row: mx.array) -> None:
        target = trunk.targets.get(start + step)
        if target is None:
            return
        (draft,) = _distributions(logits_row, draft_sampler)
        chain.starts[step - 1].append(int(start))
        chain.overlap[step - 1].append(_overlap(target, draft))
        chain.match[step - 1].append(_match(target, draft))
        chain.greedy[step - 1].append(target.probability(int(mx.argmax(logits_row).item())))

    one_row = _one_row()
    # Step 1 at every position at once: the head reads the sequence causally,
    # pair j = (trunk hidden j, token j + 1), so position j sees exactly the
    # history a live round starting at j finds, plus its own first step (in
    # the one-row mode this pass only builds the history).
    cache = rt.make_mtp_cache()
    first_hidden: dict[int, mx.array] = {}
    pairs = len(sequence) - 1
    for lo in range(0, pairs, CHUNK_ROWS):
        hi = min(pairs, lo + CHUNK_ROWS)
        logits, hidden = rt.draft_mtp(
            base[:, lo:hi],
            mx.array([sequence[lo + 1 : hi + 1]]),
            mtp_cache=cache,
            return_hidden=True,
            mtp_hidden_variant=contract.recursion,
        )
        mx.eval(hidden)
        for start in range(lo, hi):
            if start in wanted:
                first_hidden[start] = hidden[:, start - lo : start - lo + 1]
                if not one_row:
                    score(1, start, logits[0, start - lo])
    if one_row:
        # Every step as a live round runs it: one row at a time on a copy of
        # the history with room (``ONE_ROW_ENV``), the program's way when the
        # draft program is on (its capacity view), as an admitted request's.
        from . import draft_program

        with draft_program.capacity_view_scope(draft_program.enabled()):
            for start in starts:
                if start not in first_hidden or start + 2 >= len(sequence):
                    continue
                view = _room_view(cache, start, depth + 1)
                previous = base[:, start : start + 1]
                for step in range(1, depth + 1):
                    if start + step + 1 > len(sequence) - 1:
                        break
                    if keep_fed and step > 1:
                        chain.fed[(start, step)] = np.array(previous[0, -1].astype(mx.float32))
                    logits, previous = rt.draft_mtp(
                        previous,
                        mx.array([[sequence[start + step]]]),
                        mtp_cache=view,
                        return_hidden=True,
                        mtp_hidden_variant=contract.recursion,
                        position_offset=start if contract.positions == "round" else None,
                    )
                    score(step, start, logits[0, -1])
        return chain
    for start in starts:
        if start not in first_hidden:
            continue
        view = _prefix_view(cache, start + 1)
        previous = first_hidden[start]
        for step in range(2, depth + 1):
            if start + step + 1 >= len(sequence):
                break
            if keep_fed:
                chain.fed[(start, step)] = np.array(previous[0, -1].astype(mx.float32))
            logits, previous = rt.draft_mtp(
                previous,
                mx.array([[sequence[start + step]]]),
                mtp_cache=view,
                return_hidden=True,
                mtp_hidden_variant=contract.recursion,
                position_offset=start if contract.positions == "round" else None,
            )
            score(step, start, logits[0, -1])
    return chain


def _contracts(rt: Any) -> dict[str, _Contract]:
    base = str(getattr(rt.contract, "base_hidden_variant", "post_norm"))
    recursion = str(getattr(rt.contract, "hidden_variant", "post_norm"))
    other_base = "pre_norm" if base == "post_norm" else "post_norm"
    contracts = {"runtime": _Contract(base, recursion)}
    contracts[f"base_{other_base}"] = _Contract(other_base, recursion)
    for variant in ("post_norm", "pre_norm", "fc"):
        if variant != recursion:
            contracts[f"recursion_{variant}"] = _Contract(base, variant)
    contracts["positions_round"] = _Contract(base, recursion, "round")
    return contracts


# --- the comparison ---------------------------------------------------------


def _relative(live: np.ndarray, forced: np.ndarray) -> float:
    return float(np.linalg.norm(live - forced) / max(np.linalg.norm(forced), 1e-12))


def _compare_inputs(rounds: list[_LiveRound], trunk_base: mx.array, forced: _Chain, sequence: list[int]) -> dict:
    """Live against teacher-forced inputs where the two must agree: step 1 of
    every round, and step k of the rounds that kept their first k - 1 drafts."""

    by_step: dict[int, list[float]] = {}
    tokens_differ = offsets_differ = positions_set = 0
    first: dict | None = None
    for index, r in enumerate(rounds):
        for step, fed in enumerate(r.fed, start=1):
            if step > 1 and r.accepted < step - 1:
                break
            if step == 1:
                twin = np.array(trunk_base[0, r.start].astype(mx.float32))
            else:
                twin = forced.fed.get((r.start, step))
                if twin is None:
                    break
            difference = _relative(fed.hidden, twin)
            by_step.setdefault(step, []).append(difference)
            tokens_differ += int(fed.token != sequence[r.start + step])
            offsets_differ += int(fed.offset != r.start + step - 1)
            positions_set += int(fed.position is not None)
            if first is None and difference > DIFFERENT_INPUT:
                first = {"round": index, "start": r.start, "step": step, "relative_difference": round(difference, 5)}
    medians = {step: float(np.percentile(values, 50)) for step, values in by_step.items()}
    parted = [
        step
        for step in sorted(medians)
        if len(by_step[step]) >= VERDICT_ROWS and medians[step] > DIFFERENT_INPUT
    ]
    if tokens_differ or offsets_differ:
        verdict = "different tokens or offsets"
    elif parted:
        verdict = f"different hidden rows from step {parted[0]}"
    else:
        verdict = "same inputs"
    return {
        "threshold": DIFFERENT_INPUT,
        "verdict": verdict,
        "by_step": {
            str(step): {
                "n": len(values),
                "p50": round(medians[step], 6),
                "p99": round(float(np.percentile(values, 99)), 6),
                "max": round(float(np.max(values)), 6),
                "above_threshold": int(sum(v > DIFFERENT_INPUT for v in values)),
            }
            for step, values in sorted(by_step.items())
        },
        "tokens_differ": tokens_differ,
        "offsets_differ": offsets_differ,
        "explicit_positions": positions_set,
        "first_row_above_threshold": first,
    }


def _spread(values: list[int], limit: int) -> list[int]:
    if len(values) <= limit:
        return values
    picks = np.linspace(0, len(values) - 1, limit).round().astype(int)
    return [values[i] for i in sorted(set(picks.tolist()))]


def _sampler_dict(config: Any) -> dict:
    return {name: getattr(config, name, None) for name in ("temperature", "top_p", "top_k")}


def _replay(
    rt: Any,
    answer: _Answer,
    prompt_ids: list[int],
    completion: list[int],
    events: list[dict],
    *,
    contracts: tuple[str, ...] | None = None,
) -> dict:
    """The report; ``contracts`` names the chains to run (default: every
    contract), and a fixed-sequence replay keeps each round start's overlap."""

    sequence = prompt_ids + completion
    depth = max(3, answer.depth)
    first_start = len(prompt_ids) - 1
    rounds, alignment = _live_rounds(answer, events, sequence)
    candidates = [r.start for r in rounds] or list(range(first_start, len(sequence) - 2))
    starts = _spread(
        sorted({c for c in candidates if c + 2 < len(sequence)}), ONE_ROW_ROUNDS if _one_row() else MAX_ROUNDS
    )
    rows: Iterable[int] = range(first_start + 1, len(sequence) - 1)
    trunk = _read_trunk(rt, sequence, rows, answer.sampler)
    every = _contracts(rt)
    chosen = {name: every[name] for name in contracts} if contracts is not None else every
    per_start = contracts is not None
    forced = {
        name: _teacher_forced(
            rt, trunk, sequence, starts, contract, depth, answer.draft_sampler, keep_fed=name == "runtime"
        )
        for name, contract in chosen.items()
    }
    runtime = every["runtime"]
    trunk_base = trunk.post if runtime.base == "post_norm" else trunk.pre
    report = {
        "request": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(completion),
            "requested_depth": answer.depth,
            "replayed_depth": depth,
            "round_starts_replayed": len(starts),
            "sampler": _sampler_dict(answer.sampler),
            "draft_sampler": _sampler_dict(answer.draft_sampler),
            "model_path": str(getattr(rt, "model_path", "")),
            "runtime_contract": rt.contract.to_dict() if hasattr(rt.contract, "to_dict") else {},
        },
        "alignment": alignment,
        "live": _live_acceptance(rounds, sequence),
        "teacher_forced": {
            name: {"contract": vars(chosen[name]), **chain.summary(per_start=per_start)}
            for name, chain in forced.items()
        },
        "inputs": _compare_inputs(rounds, trunk_base, forced["runtime"], sequence)
        if rounds and "runtime" in forced
        else None,
    }
    return report


__all__ = ["ENV", "FIXED_ENV", "ONE_ROW_ENV", "armed", "begin", "cache_length", "finish", "one_row", "record",
           "recording"]
