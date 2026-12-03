"""``MTPLX_DRAFT_SHORTLIST=1``: draft steps propose from a shortlist of the vocabulary.

Class B, off by default: the answer's distribution is unchanged, the tokens
drawn for a given seed are not.

What it is
----------
A draft step ends by reading the proposal head: one packed row per candidate
token, 168 MB for the 65,536 rows the draft head keeps today. Nearly every
token an answer is about to produce is one the conversation has already used
or one the model itself ranked highly a moment ago. The shortlist ``S`` is
that set:

* every token id in the request's context (the prompt and what has been
  generated), and
* the ids of each target distribution the verify step read in the last 64
  rounds (the sampler's own support of every row: 20 ids a row at the native
  sampler),

newest kept, at most 16,384 ids. ``S`` is fixed before a round's first draft
step from rounds already committed; nothing of the round being drafted enters
it.

The head's packed rows for ``S`` are kept as one small matrix (2,592 bytes a
row at 8 bits: 42 MB full). New ids are written into free rows, expired ones
are masked, so a draft step reads the shortlist's matrix instead of the head.
Below 1,024 ids the draft step uses its usual head.

Why the output law does not change
----------------------------------
Speculative acceptance is exact for any proposal distribution ``q`` as long
as the ratio and the residual use the ``q`` the token was really drawn from.
Here ``q`` is the request's draft sampler applied to the logits over ``S``
(softmax over ``S``, top-k, nucleus, renormalized): the same host arithmetic,
the same uniform. A token outside ``S`` has ``q = 0``; when the target wants
it, the residual draw supplies it. The target side is untouched: the verify
step reads the whole head.

What it costs: a token the usual head would have proposed and ``S`` does not
hold is a rejected draft. The request log counts draft steps and accepted
drafts for both kinds of round, so the cost can be read from one request.

It serves the sampled draft chain only (``qwen4_draft_device_chain``), which
is how a Flash-Next round drafts at a temperature above zero.
"""

from __future__ import annotations

import os
from collections import OrderedDict, deque
from dataclasses import replace
from typing import Any, Iterable

import numpy as np

ENV = "MTPLX_DRAFT_SHORTLIST"
FLOOR = 1_024  # fewer ids than this: the usual head drafts
CAP = 16_384  # ids kept, newest first
TARGET_ROUNDS = 64  # rounds a target's ids stay without being seen again


def enabled(env: Any | None = None) -> bool:
    source = os.environ if env is None else env
    return str(source.get(ENV, "")).strip().lower() in {"1", "true", "yes", "on"}


def open_for(rt: Any, plan: Any, prompt_ids: Iterable[int]) -> "DraftShortlist | None":
    """A shortlist for this request, or None (the switch is off, or the head
    is not the packed head the draft chain's plan was claimed on)."""

    if plan is None or not enabled():
        return None
    text = getattr(getattr(rt, "model", None), "language_model", None) or getattr(rt, "model", None)
    native = getattr(text, "_mtplx_native_mtp_draft_head", None)
    head = native() if native is not None else getattr(text, "_mtplx_draft_lm_head", None)
    if (
        head is None
        or not hasattr(plan.head, "take_prescatter_input")
        or not all(hasattr(head, name) for name in ("weight", "scales", "bits", "group_size"))
        or int(head.weight.shape[0]) != int(plan.vocab_rows)
    ):
        return None
    shortlist = DraftShortlist(plan, head)
    shortlist.note_context(prompt_ids)
    return shortlist


class DraftShortlist:
    """The ids of ``S``, their rows of the head, and the plan that drafts from them."""

    def __init__(
        self,
        base_plan: Any,
        head: Any,
        *,
        floor: int = FLOOR,
        cap: int = CAP,
        target_rounds: int = TARGET_ROUNDS,
    ) -> None:
        self.base = base_plan
        self._head = head
        self.floor = max(int(floor), int(base_plan.top_k))
        self.cap = max(int(cap), self.floor)
        self.target_rounds = int(target_rounds)
        self._slot: dict[int, int] = {}
        self._stamp: "OrderedDict[int, int]" = OrderedDict()  # id -> round last noted, oldest first
        self._pinned: set[int] = set()  # context ids: they do not expire, only the cap drops them
        self._free: list[int] = []
        self._rows = 0
        self._capacity = 0
        self._pending: dict[int, int] = {}  # row -> id, rows to write before the next draft step
        self._targets: "deque[tuple[int, np.ndarray]]" = deque()
        self._round = 0
        self._context_seen = 0
        self._ids_np = np.zeros(0, dtype=np.int64)
        self._pad_np = np.zeros(0, dtype=np.float32)
        self._weight = self._scales = self._biases = self._bias = None
        self._pad = None
        self._plan = None
        self._mode: str | None = None
        self.steps = {"shortlist": 0, "whole_head": 0}
        self.accepted = {"shortlist": 0, "whole_head": 0}
        self.rounds = {"shortlist": 0, "whole_head": 0}
        self.admitted = 0
        self.dropped = 0

    # ------------------------------------------------------------ the set

    def __len__(self) -> int:
        return len(self._slot)

    def ids(self) -> np.ndarray:
        """The ids of ``S`` now (unordered)."""

        return np.fromiter(self._slot.keys(), dtype=np.int64, count=len(self._slot))

    def _drop(self, token: int) -> None:
        row = self._slot.pop(token)
        self._stamp.pop(token, None)
        self._pinned.discard(token)
        self._pending.pop(row, None)
        self._pad_np[row] = -np.inf
        self._free.append(row)
        self.dropped += 1

    def _note(self, tokens: Iterable[int], *, pinned: bool) -> None:
        for raw in tokens:
            token = int(raw)
            if token < 0 or token >= int(self.base.vocab_rows):
                continue
            if token in self._slot:
                self._stamp[token] = self._round
                self._stamp.move_to_end(token)
            else:
                if len(self._slot) >= self.cap:
                    self._drop(next(iter(self._stamp)))
                if self._free:
                    row = self._free.pop()
                else:
                    row = self._rows
                    self._rows += 1
                    if self._rows > self._capacity:
                        self._grow()
                self._slot[token] = row
                self._stamp[token] = self._round
                self._ids_np[row] = token
                self._pad_np[row] = 0.0
                self._pending[row] = token
                self.admitted += 1
            if pinned:
                self._pinned.add(token)

    def _grow(self) -> None:
        capacity = max(self.floor, 1)
        while capacity < self._rows:
            capacity *= 2
        capacity = max(min(capacity, max(self.cap, self._rows)), self._rows)
        extra = capacity - self._capacity
        self._ids_np = np.concatenate([self._ids_np, np.zeros(extra, dtype=np.int64)])
        self._pad_np = np.concatenate([self._pad_np, np.full(extra, -np.inf, dtype=np.float32)])
        if self._weight is not None:
            import mlx.core as mx

            def wider(leaf):
                return mx.concatenate([leaf, mx.zeros((extra, *leaf.shape[1:]), dtype=leaf.dtype)], axis=0)

            self._weight = wider(self._weight)
            self._scales = wider(self._scales)
            if self._biases is not None:
                self._biases = wider(self._biases)
            if self._bias is not None:
                self._bias = wider(self._bias)
        self._capacity = capacity

    def note_context(self, tokens: Iterable[int]) -> None:
        """Token ids that entered the context, oldest first."""

        ids = np.asarray(list(tokens) if not isinstance(tokens, np.ndarray) else tokens, dtype=np.int64).reshape(-1)
        if ids.size > 4 * self.cap:
            # A long prompt: only its newest distinct ids can stay.
            _values, first_from_end = np.unique(ids[::-1], return_index=True)
            last = np.sort(ids.size - 1 - first_from_end)[-self.cap :]
            ids = ids[last]
        self._note(ids.tolist(), pinned=True)

    def note_targets(self, token_rows: Any) -> None:
        """The ids of the target distributions a verify step just read."""

        ids = np.unique(np.asarray(token_rows, dtype=np.int64).reshape(-1))
        self._note(ids.tolist(), pinned=False)
        self._targets.append((self._round, ids))

    def _expire(self) -> None:
        horizon = self._round - self.target_rounds
        while self._targets and self._targets[0][0] < horizon:
            noted, ids = self._targets.popleft()
            for raw in ids.tolist():
                token = int(raw)
                if token in self._slot and token not in self._pinned and self._stamp.get(token, noted) <= noted:
                    self._drop(token)

    # ---------------------------------------------------------- the matrix

    def _flush(self) -> None:
        import mlx.core as mx

        head = self._head
        if self._weight is None:
            def empty(leaf):
                return mx.zeros((self._capacity, *leaf.shape[1:]), dtype=leaf.dtype)

            self._weight = empty(head.weight)
            self._scales = empty(head.scales)
            self._biases = empty(head.biases) if "biases" in head else None
            self._bias = empty(head.bias) if "bias" in head else None
        if self._pending:
            rows = mx.array(list(self._pending.keys()), dtype=mx.int32)
            ids = mx.array(list(self._pending.values()), dtype=mx.int32)
            self._weight[rows] = mx.take(head.weight, ids, axis=0)
            self._scales[rows] = mx.take(head.scales, ids, axis=0)
            if self._biases is not None:
                self._biases[rows] = mx.take(head.biases, ids, axis=0)
            if self._bias is not None:
                self._bias[rows] = mx.take(head.bias, ids, axis=0)
            self._pending.clear()
        self._pad = mx.array(self._pad_np).astype(head.scales.dtype)
        self._plan = replace(
            self.base,
            head=self,
            ids_np=self._ids_np.copy(),  # the round's own table: later notes do not reach it
            ids_mx=mx.array(self._ids_np.astype(np.int32)),
            rows=self._capacity,
            ascending=False,
        )

    # The plan's head surface (``qwen4_draft_device_chain._compact_row``).
    def take_prescatter_row(self, dense: Any) -> Any:
        """The draft logits over ``S`` for the step that produced ``dense``:
        its head input through the shortlist's rows; empty rows are -inf."""

        import mlx.core as mx

        x = self.base.head.take_prescatter_input(dense)
        if x is None:
            return None
        row = mx.quantized_matmul(
            x,
            self._weight,
            scales=self._scales,
            biases=self._biases,
            transpose=True,
            group_size=int(self._head.group_size),
            bits=int(self._head.bits),
        )
        if self._bias is not None:
            row = row + self._bias
        return row.reshape(-1) + self._pad

    # ------------------------------------------------------------ a round

    def plan(self, generated: list[int]) -> Any:
        """The plan this round's draft steps use: the shortlist's once it
        holds ``floor`` ids, else the usual head's. Call once, before the
        round's first draft step."""

        self._round += 1
        self._expire()
        if len(generated) > self._context_seen:
            self._note(generated[self._context_seen :], pinned=True)
            self._context_seen = len(generated)
        if len(self._slot) < self.floor:
            self._mode = "whole_head"
            return self.base
        self._flush()
        self._mode = "shortlist"
        return self._plan

    def note_round(self, drafted: int, accepted: int) -> None:
        """Count a round's draft steps and accepted drafts under the head that drafted it."""

        mode, self._mode = self._mode, None
        if mode is None:
            return
        self.rounds[mode] += 1
        self.steps[mode] += int(drafted)
        self.accepted[mode] += int(accepted)

    def report(self) -> dict[str, Any]:
        return {
            "size": len(self._slot),
            "rows": int(self._capacity),
            "floor": self.floor,
            "cap": self.cap,
            "ids_admitted": self.admitted,
            "ids_dropped": self.dropped,
            "rounds": dict(self.rounds),
            "draft_steps": dict(self.steps),
            "accepted_drafts": dict(self.accepted),
        }
