"""DSpark proposals drawn on the GPU from the drafter's own law, and the per-round depth.

``propose`` runs RC6's drafter arithmetic unchanged (the three backbone blocks at the
trained width of 8 slots including the anchor, the vocabulary head over the proposal
rows, the low-rank Markov walk with the folded table) and replaces the proposal choice:

* temperature 0 or the seed-match rule: the argmax of each Markov row, as RC6 does
  (lowest index on ties, the same token ``mx.argmax`` picks);
* the ratio rule at temperature T > 0: a draw from ``q = softmax(cap(scores) / T)``, the
  drafter's soft-capped law at the request temperature, by the same exponential race as
  the target side (``fast.round``), keyed by (seed, absolute position, draft purpose).

It returns the proposal ids as a device array (no host read) and the exact law rows the
draws used (``round.DraftLaw``), which ``round.decide`` needs for min(1, p/q) and the
residual. The drafter's caches are only read: observing accepted rows stays the commit's
job (``lanes/SIGNATURES.md``).

``DepthByYield`` chooses how many proposals to verify each round from the yield the
recent rounds actually had, per text channel, against a table of round cost by verify
width. It reads nothing from the device: its inputs are the accepted counts the host
already holds after each packet. Because every input is a function of the token history
and the seed, the same request with the same seed makes the same choices.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx

from . import round as rnd


def _anchor_ids(anchor):
    if isinstance(anchor, mx.array):
        return anchor.astype(mx.int32).reshape(1, 1)
    return mx.array([[int(anchor)]], mx.int32)


def propose(drafter, target, anchor, cache, count, *, position, seed, temperature=1.0,
            sample=True, cap=None, precision="bf16", shape=None, filters=None):
    """``count`` proposals (1 to 7) after ``anchor``; returns (ids (count,) int32, DraftLaw).

    ``position`` is the absolute position of the first proposal (the token after the
    anchor), an int or a uint32 array. ``sample`` False keeps RC6's argmax proposals (the
    seed-match rule). ``cap`` defaults to the target's final soft cap. ``precision`` "f32"
    scores each Markov step in float32 (the vocabulary head's panel kernel with float32
    output for the base row, the same kernel over [signal, 1] and the folded table for the
    bias) instead of RC6's bfloat16 rounding; both read the same bytes, and either law is
    exact under both acceptance rules because the decision uses the law actually drawn.
    ``shape`` (a request's ``ClientControlledDraw.shape_scores`` at the draft temperature) is
    applied to each step's soft-capped scores before its law: a client's bias and min-p floor
    on the proposals too (efficiency; the law returned is the shaped law the draws used).
    """
    if precision not in ("bf16", "f32"):
        raise ValueError(f"unknown drafter precision {precision!r}")
    if not 1 <= count < drafter.width:
        raise ValueError("DSpark proposal count exceeds its trained block")
    greedy = (not sample) or (not temperature or temperature <= 0)
    if cap is None:
        cap = target.config.get("final_logit_softcapping") or 0.0
    embed = target.embed_tokens(_anchor_ids(anchor))
    dtype = embed.dtype
    masks = mx.broadcast_to(drafter.mask, (1, drafter.width - 1, embed.shape[-1]))
    h, residual = mx.concatenate([embed, masks], axis=1), None
    for i, block in enumerate(drafter.blocks):
        h, residual = block(h, residual, cache[i])
    h = mx.fast.rms_norm(
        h.astype(mx.float32) + residual.astype(mx.float32),
        drafter.output_norm,
        drafter.cfg["rms_norm_eps"],
    ).astype(dtype)[:, 1 : count + 1]
    from ..model import linear

    head = drafter.draft_head(target) if hasattr(drafter, "draft_head") else target.unembed
    if precision == "f32":
        from ..head import vocabulary_logits

        base = vocabulary_logits(h, head, drafter.vocab)
    else:
        base = linear(h, head)[..., : drafter.vocab]
    rank = drafter.cfg["markov_rank"]
    weights = drafter.markov["rnn_proj.weight"].astype(mx.float32)
    inputs = mx.concatenate([h, mx.broadcast_to(cache[-1][0], h.shape)], axis=-1)
    conditioned = linear(inputs.astype(mx.float32), weights[:, 2 * rank :]) + drafter.markov[
        "rnn_proj.bias"
    ].astype(mx.float32)
    packed_fold = drafter.fold_packed(target.unembed) if hasattr(drafter, "fold_packed") else None
    folded = None if packed_fold is not None else drafter.fold(target.unembed)
    start = position if isinstance(position, mx.array) else mx.array(int(position), mx.uint32)
    start = start.astype(mx.uint32).reshape(())
    seed_words = seed if isinstance(seed, mx.array) else rnd._seed_words(seed)
    state = mx.zeros((1, rank), dtype)
    prev = _anchor_ids(anchor).reshape(1)
    picks, laws, stats, confidence = [], [], [], []
    for i in range(count):
        step_in = mx.concatenate([state, drafter.markov["markov_w1.weight"][prev]], axis=-1)
        update = (
            linear(step_in.astype(mx.float32), weights[:, : 2 * rank]) + conditioned[:, i]
        ).astype(dtype)
        gate, candidate, output = mx.split(update, 3, axis=-1)
        gate = mx.sigmoid(gate.astype(mx.float32)).astype(dtype)
        state = gate * state + (1 - gate) * mx.tanh(candidate.astype(mx.float32)).astype(dtype)
        signal = mx.tanh(output.astype(mx.float32)).astype(dtype)
        if packed_fold is not None:
            fq, fb = packed_fold
            bias = fq.product(signal).astype(mx.float32 if precision == "f32" else dtype) + fb.astype(
                mx.float32 if precision == "f32" else dtype
            )
        elif precision == "f32":
            ext = mx.concatenate([signal, mx.ones((1, 1), dtype)], axis=-1)[None]
            bias = vocabulary_logits(ext, folded, drafter.vocab)[0]
        else:
            bias = mx.addmm(folded[:, -1], signal, folded[:, :-1].T)
        scores = base[:, i] + bias
        row_cap = cap
        if shape is not None:
            scores = scores.astype(mx.float32)
            scores = shape(mx.tanh(scores / cap) * cap if cap else scores)
            row_cap = 0.0
        if greedy:
            law, st = rnd.law_rows(scores, temperature=None, cap=0.0, write=True)
        else:
            law, st, _ = rnd.sampled_rows(scores, temperature=temperature, cap=row_cap, filters=filters)
        token, lse = rnd.sample_rows(law, st, positions=(start + i).reshape(1), seed=seed_words,
                                     purpose=rnd.PURPOSE_DRAFT, greedy=greedy)
        prev = token
        picks.append(token)
        laws.append(law)
        stats.append(st)
        if not greedy:
            confidence.append((mx.take_along_axis(law, token[:, None], axis=1)[:, 0] - lse[:, 0]) - lse[:, 1])
    ids = mx.concatenate(picks)
    law = rnd.DraftLaw(mx.concatenate(laws), mx.concatenate(stats), point_mass=greedy,
                       log_q=mx.concatenate(confidence) if confidence else None)
    return ids, law


# ------------------------------------------------------------------ depth on the device

#: Acceptance of a tested proposal by the drafter's own probability of it, q_i(x_i), on the
#: real-history study (outputs/inkling-fast-20261121/summary/l4/receipts/acceptance-study-2.json,
#: 813 ratio rounds, made monotone): bin edges and acceptance per bin.
CONFIDENCE_EDGES = (0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99)
CONFIDENCE_ACCEPT = (0.26, 0.26, 0.45, 0.565, 0.59, 0.59, 0.81, 0.95)


def choose_depth(log_q, cost_ms, *, edges=CONFIDENCE_EDGES, accept=CONFIDENCE_ACCEPT, min_depth=1):
    """How many of the drafted proposals to verify, chosen on the device from the drafter's
    confidence: (1,) uint32, lazy. Each position's acceptance is read from the calibration
    by its q_i(x_i); the count maximises expected tokens per ms with ``cost_ms[k]`` the
    round cost at k proposals. Pair it with ``round.decide(..., offered=k)`` on a panel of
    fixed width whose expensive per-row work is skipped past k (no host read either way).

    Not wired into the round, and not to be: it chooses how many positions to offer after
    seeing the tokens drawn there, which biases the output law (review 1: with target and
    draft agreeing on A 0.9 / B 0.1 at the second position, A is emitted with probability
    0.99). A depth rule may read only committed history (``DepthByYield`` does) or the
    draft distribution at a position before its token is drawn.
    """
    conf = mx.exp(log_q.astype(mx.float32))
    bins = mx.sum(conf[:, None] >= mx.array(edges, mx.float32)[None, :], axis=1)
    rate = mx.take(mx.array(accept, mx.float32), bins)
    expected = 1.0 + mx.cumsum(mx.cumprod(rate))
    k = int(log_q.shape[0])
    cost = mx.array([float(c) for c in cost_ms[1 : k + 1]], mx.float32)
    value = expected / cost
    if min_depth > 1:
        value = mx.where(mx.arange(k) + 1 < min_depth, -1.0, value)
    return (mx.argmax(value) + 1).astype(mx.uint32).reshape(1)


# ------------------------------------------------------------------ depth by yield

#: Round cost (ms) by proposal count 0..7 on RC6's verify path at 2,122 tokens of context:
#: draft(k) + verify(k + 1) + commit, from the round census (outputs/inkling-fast-20261121/
#: summary/l4/receipts/round-census-rc6.json). Long-context and fused-path tables replace it
#: as they are measured; only the ratios between entries steer the choice.
RC6_COST_MS_2K = (34.3, 46.2, 54.6, 63.0, 70.4, 77.7, 85.1, 92.5)

#: Protocol channel tokens of Inkling 2 Mini (tokenizer added tokens).
CHANNELS = {200008: "reasoning", 200004: "text", 200049: "tool", 200057: "tool", 200024: "tool"}


#: Reference context length (tokens) at which ``measure_round_costs`` / ``round_program.warm``
#: measures the base round-cost table.
REF_CONTEXT_TOKENS = 1100
#: Additional fixed KV-scan cost per 1,000 tokens above ``REF_CONTEXT_TOKENS`` as a share of
#: ``cost_ms[0]`` (8 global target visits + 1 global draft block read ~36 MB / 1K tokens once per
#: panel, amortized across all ``k + 1`` verify rows; ~0.45% of a ~8 GB active 1-row step per 1K).
KV_FIXED_RATIO_PER_1K = 0.0045
#: Small per-proposal attention compute increment per 1,000 extra tokens as a share of ``cost_ms[0]``.
KV_ROW_RATIO_PER_1K = 0.00015
#: Context length above which ``DepthByYield`` snaps deterministically to the odd-depth ladder
#: ``LONG_CONTEXT_DEPTHS`` so newly grown global KV bank capacities (> 4,096) compile half as many
#: replay programs while remaining 100% deterministic (pure function of ``context_tokens``).
LONG_CONTEXT_LADDER_FROM = 4096
LONG_CONTEXT_DEPTHS = (1, 3, 5, 7)
#: Beta-Geometric concentration parameter M accounting for bursty token-to-token acceptance
#: variance (Jensen's inequality: E[P^j] > E[P]^j), preventing systematic under-drafting on
#: prose and conversational workloads where easy phrases and hard choices alternate.
ACCEPTANCE_DISPERSION = 12.0
#: Minimum relative expected tok/s improvement required to switch depth from the previous round,
#: damping noisy oscillation across adjacent widths.
SWITCH_HYSTERESIS = 0.03


def allowed_depths(low: int, limit: int, context_tokens: int | None) -> tuple[int, ...]:
    """Deterministic candidate proposal counts for ``DepthByYield.choose``.

    At short contexts (``context_tokens is None`` or ``<= LONG_CONTEXT_LADDER_FROM``), every depth
    in ``[low, limit]`` is eligible (all pre-warmed at model load). Above
    ``LONG_CONTEXT_LADDER_FROM``, restricts deterministically to odd depths ``(1, 3, 5, 7)``
    within ``[low, limit]`` so newly grown global KV bank capacities trigger at most half as many
    cold replay compilations. Pure function of ``(low, limit, context_tokens)`` — zero mutable
    cache-state dependence, preserving 100% seeded determinism.
    """
    if limit < low:
        return (low,)
    if context_tokens is None or int(context_tokens) <= LONG_CONTEXT_LADDER_FROM:
        return tuple(range(low, limit + 1))
    if limit == 0:
        return (0,)
    odd = tuple(k for k in range(low, limit + 1) if k % 2 == 1)
    if odd:
        return odd
    return (limit,)


def context_adjusted_costs(
    cost_ms,
    context_tokens: int | None,
    *,
    ref_context_tokens: int = REF_CONTEXT_TOKENS,
    kv_fixed_ratio_per_1k: float = KV_FIXED_RATIO_PER_1K,
    kv_row_ratio_per_1k: float = KV_ROW_RATIO_PER_1K,
) -> tuple[float, ...]:
    """Deterministically scale ``cost_ms`` for long-context KV scans (32K–200K+).

    Global attention reads O(context_tokens) of KV cache once per panel regardless of verify width,
    raising the fixed round cost relative to the marginal per-proposal cost and smoothly favoring
    deeper draft panels at long contexts. Depends only on ``cost_ms`` and ``context_tokens``
    (zero wall-clock state), preserving seeded determinism.
    """
    base = tuple(float(c) for c in cost_ms)
    if not base or context_tokens is None:
        return base
    extra_1k = max(0.0, (float(context_tokens) - float(ref_context_tokens)) / 1000.0)
    if extra_1k <= 0.0 or base[0] <= 0.0:
        return base
    one_row = base[0]
    fixed_add = one_row * kv_fixed_ratio_per_1k * extra_1k
    row_add = one_row * kv_row_ratio_per_1k * extra_1k
    return tuple(c + fixed_add + row_add * k for k, c in enumerate(base))


@dataclass
class DepthByYield:
    """Per-round proposal count from the yield recent rounds actually had, per text channel.

    ``cost_ms[k]`` is the round cost with k proposals (verify width k + 1; k = 0 is a plain
    step that still keeps the draft history). Each channel keeps a smoothed acceptance rate ``a``
    over tested proposals, and predicts expected accepted tokens under a Beta-Geometric model
    (``dispersion`` M) that accounts for bursty acceptance across phrases so prose and chat do
    not systematically under-draft. The choice maximises expected tokens per ms with mild
    hysteresis (``switch_hysteresis``) against width oscillation; above ``LONG_CONTEXT_LADDER_FROM``
    it snaps deterministically to odd depths ``(1, 3, 5, 7)`` to halve cold capacity compiles.
    Every input is a function of the token history and ``context_tokens``, so a seeded request
    makes the same choices every time.
    """

    cost_ms: tuple
    max_depth: int = 7
    min_depth: int = 1
    prior: float = 0.72
    #: per-channel starting rates, calibrated across reasoning, prose, chat, and code/tool calls
    channel_prior: dict = field(default_factory=lambda: {"reasoning": 0.68, "tool": 0.84, "text": 0.72})
    prior_weight: float = 10.0
    decay: float = 0.92
    dispersion: float = ACCEPTANCE_DISPERSION
    switch_hysteresis: float = SWITCH_HYSTERESIS
    ref_context_tokens: int = REF_CONTEXT_TOKENS
    channel: str = "text"
    _hits: dict = field(default_factory=dict)
    _tries: dict = field(default_factory=dict)
    choices: list = field(default_factory=list)

    def _prior(self, channel):
        return self.channel_prior.get(channel, self.prior) if self.channel_prior else self.prior

    def rate(self, channel=None):
        channel = self.channel if channel is None else channel
        hits = self._hits.get(channel, self._prior(channel) * self.prior_weight)
        tries = self._tries.get(channel, self.prior_weight)
        return hits / tries if tries > 0 else self._prior(channel)

    def expected_tokens(self, k, rate=None):
        a = self.rate() if rate is None else float(rate)
        a = min(max(a, 0.0), 1.0)
        m = float(self.dispersion)
        total, chain = 1.0, 1.0
        for i in range(k):
            if m > 0.0:
                chain *= (m * a + i) / (m + i)
            else:
                chain *= a
            total += chain
        return total

    def choose(self, remaining=None, context_tokens=None):
        """The proposal count for the next round."""
        a = self.rate()
        costs = context_adjusted_costs(
            self.cost_ms, context_tokens, ref_context_tokens=self.ref_context_tokens
        )
        limit = min(self.max_depth, len(costs) - 1)
        if remaining is not None:
            limit = min(limit, max(0, int(remaining) - 1))
        low = min(self.min_depth, limit)
        candidates = allowed_depths(low, limit, context_tokens)
        best, best_rate = candidates[0], -1.0
        rates: dict[int, float] = {}
        for k in candidates:
            value = self.expected_tokens(k, a) / costs[k]
            rates[k] = value
            if value > best_rate * (1.0 + 1e-6):
                best, best_rate = k, value
        if self.choices and self.switch_hysteresis > 0.0:
            prev = self.choices[-1]
            if prev in rates and prev != best:
                if best_rate <= rates[prev] * (1.0 + self.switch_hysteresis):
                    best = prev
        self.choices.append(best)
        return best

    def follow(self, tokens):
        """Move to the channel of the last protocol channel token in ``tokens``: the prompt
        once at the start of a request (a generation prompt usually opens the reasoning
        channel itself), then each round's emitted tokens."""
        for token in reversed(tokens):
            channel = CHANNELS.get(int(token))
            if channel is not None:
                self.channel = channel
                break
        return self.channel

    def observe(self, offered, accepted, tokens=()):
        """Record a round (``offered`` proposals, the first ``accepted`` kept), then follow
        the channel of the emitted tokens for the next choice."""
        channel = self.channel
        hits = self._hits.get(channel, self._prior(channel) * self.prior_weight) * self.decay
        tries = self._tries.get(channel, self.prior_weight) * self.decay
        # proposals actually tested: every accepted one plus the first rejected one
        tested = min(offered, accepted + 1)
        self._hits[channel] = hits + accepted
        self._tries[channel] = tries + tested
        self.follow(tokens)
