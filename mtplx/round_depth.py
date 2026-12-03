"""The draft depth of each round, chosen from the rounds that finished.

A deeper round drafts more tokens, but every draft step and every extra verify
row costs time, and a draft is worth something only when every draft before
it is kept. So the depth that writes the most tokens per second depends on
the model, the pack, the content and the context, and it moves inside one
answer. This policy reads it from the answer's own finished rounds and from
how sure the draft head is of each draft of the round it is drafting:

* **acceptance**: for every step, how often a draft of that step was kept
  given how sure the head was of it (its probability among its top choices),
  in bins, as a decaying count;
* **cost**: for every depth, the wall time of a round that drafted that many
  tokens, as a decaying average; and the rate of the decode (committed tokens
  per millisecond). The first rounds of a width pay one-time costs (its graph
  traced, its native program recorded and checked), so a round far faster
  than its depth's average replaces it, and a far slower one counts as
  merely slow.

After each draft step the round drafts one more only if the token it expects
to gain (the chance that every draft so far is kept, times the chance the next
one is) is worth more than the time one more step costs, at the rate the
decode already runs. Easy text goes deep, a hard passage stops at the first
draft, and depth 1 is what is left when nothing deeper pays: a deeper setting
never loses to depth 1 by more than the rounds it spends measuring. Those are
probes: the first rounds draft each depth ``FIRST_MEASURES`` times in a row,
deepest first, a depth whose estimate just fell by more than ``SETTLED`` is
drafted again at once, and one round in ``PROBE_EVERY`` re-measures the depth
measured longest ago.

A width's first rounds cost more than it will from then on (MLX serves them
while the native engine records and checks the width's program), and one-time
costs only add. So an estimate falls half the way to a cheaper round at once
(``FALL_ALPHA``) and rises toward a dearer one slowly (``COST_ALPHA``). Before
this (V3 night 2, window ``leadw4``) a depth's estimate started from its first,
slow round and was re-measured one round in 96, so on the repaired 35B head
the policy priced depths 2 and 3 at about 20 and 25 ms where they cost 13.4 and
16.1, and ended 97% of rounds after one draft (178.5 tok/s against 223.3 at a
pinned depth 3; the lead's simulation, ``T/research/round_depth_sim.py``,
reproduces it).

The output distribution does not depend on how many tokens a round drafts:
each draft is verified exactly, and when to stop is decided from the draft
head's outputs alone (class B: one seed's tokens differ, their law does not).

``generate_mtpk`` drives it through its policy interface: ``current_depth``
before a round, ``should_continue_after_draft`` after each draft step,
``observe`` after the verify.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: Bins of the head's confidence in a draft (its top probability), per step.
CONFIDENCE_BINS = 10
#: Weight of the past against one new outcome in a bin (decaying counts).
DECAY = 0.98
#: A bin's prior is its own confidence, worth this many outcomes.
PRIOR_WEIGHT = 2.0
#: Weight of one round in the cost and rate averages.
COST_ALPHA = 0.05
#: One round in this many re-measures the depth measured longest ago.
PROBE_EVERY = 48
#: Rounds each depth is drafted in a row when the policy starts, deepest first:
#: enough to get past a width's one-time rounds and settle its estimate.
FIRST_MEASURES = 6
#: Share of the gap a cheaper round closes at once (a dearer one: COST_ALPHA).
FALL_ALPHA = 0.5
#: An estimate that just fell by more than this share is measured again at once.
SETTLED = 0.10
#: Wall times above this are not a round (a queue wait, a tool round trip).
MAX_ROUND_MS = 5000.0
#: A round this many times faster than a depth's estimate means the estimate
#: held a one-time cost (a verify graph traced, a native program recorded and
#: checked): the estimate starts again from it. A round this many times
#: slower is such a cost itself, and counts as this many times the estimate.
ONE_TIME_FACTOR = 2.0


@dataclass
class _Count:
    kept: float = 0.0
    seen: float = 0.0

    def rate(self, prior: float) -> float:
        return (self.kept + PRIOR_WEIGHT * prior) / (self.seen + PRIOR_WEIGHT)

    def add(self, kept: bool) -> None:
        self.kept = DECAY * self.kept + float(kept)
        self.seen = DECAY * self.seen + 1.0


@dataclass
class RoundDepth:
    """The ``adaptive_policy`` of ``generate_mtpk`` that chooses each round's depth."""

    max_depth: int
    min_depth: int = 1
    wants_draft_metrics: bool = field(default=True, init=False)
    accepts_cycle_ms: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        if not 1 <= self.min_depth <= self.max_depth:
            raise ValueError("need 1 <= min_depth <= max_depth")
        self.current_depth = self.max_depth
        self._by_confidence = [[_Count() for _ in range(CONFIDENCE_BINS)] for _ in range(self.max_depth)]
        self._by_step = [_Count() for _ in range(self.max_depth)]
        self._round_ms: dict[int, float] = {}
        self._measured_at: dict[int, int] = {}
        self._tokens_per_round = 0.0
        self._ms_per_round = 0.0
        self._confidence: list[float] = []
        self._rounds = 0
        # The first rounds measure every depth FIRST_MEASURES times in a row,
        # deepest first.
        self._probes = [
            depth for depth in range(self.max_depth, self.min_depth - 1, -1) for _ in range(FIRST_MEASURES)
        ]

    # --- the estimates -------------------------------------------------------

    @staticmethod
    def _bin(confidence: float) -> int:
        return min(CONFIDENCE_BINS - 1, max(0, int(confidence * CONFIDENCE_BINS)))

    def kept_chance(self, step: int, confidence: float) -> float:
        """How likely a draft of ``step`` (1-based) made with this confidence is
        kept, once every draft before it was."""

        return self._by_confidence[step - 1][self._bin(confidence)].rate(prior=confidence)

    def step_rate(self, step: int) -> float:
        """How often a draft of ``step`` is kept among the rounds that reached it."""

        return self._by_step[step - 1].rate(prior=0.5)

    def round_ms(self, depth: int) -> float | None:
        """A round's wall time at ``depth``: measured, or on the line through the
        two nearest measured depths."""

        if depth in self._round_ms:
            return self._round_ms[depth]
        measured = sorted(self._round_ms)
        if len(measured) < 2:
            return None
        low, high = (measured[0], measured[1]) if depth < measured[0] else (measured[-2], measured[-1])
        slope = (self._round_ms[high] - self._round_ms[low]) / (high - low)
        return self._round_ms[low] + slope * (depth - low)

    def rate(self) -> float | None:
        """Committed tokens per millisecond of the decode so far."""

        return self._tokens_per_round / self._ms_per_round if self._ms_per_round > 0.0 else None

    # --- the loop's interface ------------------------------------------------

    def should_continue_after_draft(self, *, drafted_depth: int, max_depth: int, draft_metrics: dict) -> dict:
        """Whether the round drafts step ``drafted_depth + 1``."""

        if drafted_depth <= 1:
            # A round's first draft: what a round that ended without being
            # observed left here is not this round's.
            self._confidence = []
        self._confidence.append(float(draft_metrics.get("top1_prob_topk", 0.5)))
        # The loop asks after every step, its last one too, and ends the round
        # at its own bound itself: there is nothing to decide (and no deeper
        # step to estimate). Past the policy's own deepest step the round stops.
        if drafted_depth >= int(max_depth):
            return {"continue": True, "reason": "at_max"}
        if drafted_depth >= self.max_depth:
            return {"continue": False, "reason": "max_depth"}
        if self._probes:
            return {"continue": drafted_depth < self._probes[0], "reason": "probe"}
        if drafted_depth < self.min_depth:
            return {"continue": True, "reason": "min_depth"}
        here, deeper, rate = self.round_ms(drafted_depth), self.round_ms(drafted_depth + 1), self.rate()
        if here is None or deeper is None or rate is None:
            return {"continue": True, "reason": "unmeasured"}
        reach = 1.0
        for step, confidence in enumerate(self._confidence, start=1):
            reach *= self.kept_chance(step, confidence)
        gain = reach * self.step_rate(drafted_depth + 1)
        cost = rate * max(0.0, deeper - here)
        return {"continue": gain >= cost, "gain": round(gain, 4), "cost": round(cost, 4)}

    def observe(self, *, attempted_depth: int, accepted_depths: int, cycle_ms: float | None = None) -> dict:
        """Learn from a finished round."""

        attempted = max(1, min(int(attempted_depth), self.max_depth))
        accepted = max(0, min(int(accepted_depths), attempted))
        before = self._round_ms.get(attempted)
        # Steps after the first rejected one were never verified: no outcome.
        for step in range(1, min(attempted, accepted + 1) + 1):
            kept = step <= accepted
            self._by_step[step - 1].add(kept)
            if step <= len(self._confidence):
                self._by_confidence[step - 1][self._bin(self._confidence[step - 1])].add(kept)
        if cycle_ms is not None and 0.0 < cycle_ms < MAX_ROUND_MS:
            self._learn_cost(attempted, accepted, float(cycle_ms))
        probed = self._probes.pop(0) if self._probes and attempted == self._probes[0] else None
        after = self._round_ms.get(attempted)
        if (
            before is not None
            and after is not None
            and after < before * (1.0 - SETTLED)
            and (not self._probes or self._probes[0] != attempted)
        ):
            # Still falling (a width past its one-time rounds): measure it
            # again next round instead of PROBE_EVERY rounds from now.
            self._probes.insert(0, attempted)
        self._confidence = []
        self._rounds += 1
        # A shallower round never costs more than a deeper one: an estimate
        # several times a deeper depth's still holds a one-time cost, and is
        # measured next (noise between two close depths is left alone).
        deeper = self._round_ms.get(attempted)
        for depth in range(self.min_depth, attempted):
            stale = deeper is not None and self._round_ms.get(depth, 0.0) > ONE_TIME_FACTOR * deeper
            if stale and depth not in self._probes:
                self._probes.append(depth)
        if not self._probes and self._rounds % PROBE_EVERY == 0:
            self._probes.append(min(self._depths(), key=lambda depth: self._measured_at.get(depth, -1)))
        return {
            "attempted_depth": attempted,
            "accepted_depths": accepted,
            "probed": probed,
            "next_probe": self._probes[0] if self._probes else None,
            "rate_tokens_per_ms": None if self.rate() is None else round(self.rate(), 5),
        }

    def _depths(self) -> range:
        return range(self.min_depth, self.max_depth + 1)

    def _learn_cost(self, attempted: int, accepted: int, cycle_ms: float) -> None:
        previous = self._round_ms.get(attempted)
        if previous is None or cycle_ms * ONE_TIME_FACTOR < previous:
            # A depth's first round, or one that shows the estimate held a
            # one-time cost (the first rounds of a width trace its graph).
            sample = self._round_ms[attempted] = cycle_ms
        elif cycle_ms < previous:
            # Cheaper: one-time costs only add, so the lower sample is the
            # truer one; fall half the way at once.
            sample = cycle_ms
            self._round_ms[attempted] = previous + FALL_ALPHA * (sample - previous)
        else:
            sample = min(cycle_ms, previous * ONE_TIME_FACTOR)
            self._round_ms[attempted] = previous + COST_ALPHA * (sample - previous)
        self._measured_at[attempted] = self._rounds
        tokens = accepted + 1.0
        if self._ms_per_round == 0.0 or sample * ONE_TIME_FACTOR < self._ms_per_round:
            self._tokens_per_round, self._ms_per_round = tokens, sample
        else:
            self._tokens_per_round += COST_ALPHA * (tokens - self._tokens_per_round)
            self._ms_per_round += COST_ALPHA * (sample - self._ms_per_round)


__all__ = ["RoundDepth"]
