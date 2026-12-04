"""``MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN`` -- the sampled draft chain, one eval per round.

The problem
-----------
At ``temperature > 0`` the stock draft loop is strictly serial.  Every draft
depth runs one MTP forward, blocks on one ``mx.eval`` of its K20 support, builds
the proposal distribution on the host, draws the token with the request's NumPy
generator, and only then can the next depth's forward be built, because that
forward consumes the drawn token.  Depth 3 therefore costs three blocking
syncs per round before the verify sync, and the GPU idles while the host builds
and encodes each next depth.  The one-eval chain in ``generation.py`` exists for
greedy requests only, where the next token is an ``argmax`` the device can take
by itself.

What this module does
---------------------
It lets the device *predict* the host's draw so the next depth can be chained
without a sync, and lets the host *prove* every prediction afterwards:

1. Before the round the host draws the ``D`` uniforms the serial lane would
   have drawn, in the same order from the same generator (``Generator.choice``
   with ``p=`` draws exactly one ``random()`` double and does a right-sided
   ``searchsorted`` on the normalized cdf; :func:`host_pick` is that, and
   ``tests/test_qwen4_draft_device_chain.py`` pins the equivalence).
2. On the device, per depth: the K20 support of the FR-Spec head's compact
   65,536-row output (never the 248,320-lane scatter), the nucleus filter, the
   id-ascending cdf, and the inverse-cdf pick for that depth's uniform, all in
   float32.  The picked id feeds the next depth's forward as a lazy array.  One
   ``mx.eval`` materializes all depths.
3. On the host, per depth, the SAME arithmetic the serial reader runs (float64
   cumulative sums, ``cumulative_before < top_p``, id-ascending renormalized
   distribution) on the same three device arrays, and the same inverse-cdf
   pick.  The host result is the authority: it is the token that is drafted and
   the distribution that enters the acceptance ratio.
4. If the device's float32 prediction ever disagrees with the host's float64
   pick (a uniform within rounding distance of a cdf edge), the chain is cut at
   that depth: the MTP cache is rolled back to the offset recorded before the
   first forward that consumed the wrong token, and the remaining depths run
   serially with the already drawn uniforms.  Nothing downstream ever sees a
   device-only decision.

Exactness
---------
With the compact vocabulary this is class B relative to full-vocabulary
sampling. The host confirms each draw against the serial compact reader.

The drafted tokens, the proposal distributions and the generator stream are,
by construction, exactly those of the serial compact-row reader
(:func:`serial_read`), for every seed: same candidates, same float64 host
arithmetic, same uniforms in the same order.  The device prediction is never
trusted, only confirmed.  Against the older dense-row reader the proposal
``q`` can differ by a few ULP of ``logsumexp`` (a 65,536-lane reduction against
a 248,320-lane one whose extra lanes contribute exactly ``+0.0``; see
``qwen4_draft_k20_prescatter``), which moves ``q`` and never the output law:
the acceptance ratio is taken against the ``q`` the token was really drawn
from.

Cutoff ties follow ``MTPLX_QWEN4_RELAXED_DRAFT_TIES`` semantics (the Flash-Next
lane default): the support is ``argpartition``'s top ``k`` with no tie proof
superset, so which of several *exactly equal* logits at the cutoff enters the
support is the partition's choice.  Whatever that choice is, it is the support
the token is drawn from and the support the ratio sees.

NO device work happens at import.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

import numpy as np

from .sampling import SamplerConfig, SparseDistribution


_ENV_VAR = "MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN"


def is_enabled(env: Any | None = None, *, default: bool = False) -> bool:
    source = os.environ if env is None else env
    value = source.get(_ENV_VAR)
    return default if value is None else str(value).strip().lower() in {"1", "true", "yes", "on"}


_PIPELINE_ENV_VAR = "MTPLX_QWEN4_DRAFT_CHAIN_PIPELINE"


def pipeline_enabled(env: Any | None = None) -> bool:
    """Overlap the chain's host work with its GPU work (default on).

    The chain builds every depth lazily and evaluates once, so the GPU waits
    for the host to build all the depths, and the host then waits for the GPU
    to run them.  Metal timeline, 2026-09-20, Flash-Next at 4K: 2.3 ms of GPU
    idle between the verify and the draft, 5.5 ms between the draft and the
    next verify, 20% of a 38.5 ms round.  With this on, each depth is handed
    to the GPU as soon as it is built, and the host reads depth d (and warms
    the verify window's n-gram rows for it) while the GPU runs depth d+1.
    The arrays, the uniforms and the host arithmetic are the same, so tokens,
    proposals and the generator stream do not change.
    ``MTPLX_QWEN4_DRAFT_CHAIN_PIPELINE=0`` restores the single evaluation.
    """

    source = os.environ if env is None else env
    raw = str(source.get(_PIPELINE_ENV_VAR, "1")).strip().lower()
    return raw not in {"0", "false", "no", "off"}


#: The size of the draft head's cache past which a depth's writes wait for the
#: depth before it (``writes_wait``).
#:
#: A draft step writes one row into each buffer of the draft head's cache: the
#: attention keys and values, the indexer's raw keys, and every fourth row the
#: pooled blocks. MLX writes a slice update in place only when nothing else
#: holds the buffer, and a command buffer that has not finished holds every
#: buffer it reads. The pipelined chain hands depth d + 1 to the GPU while
#: depth d's attention still runs, so each write of depths 2 and 3 copied its
#: whole buffer: the keys and values are 268 MB at a 128K bank and 537 MB at
#: 256K. On the M5 Max, three draft steps of the head's attention at 131K rows
#: took 4.5 ms pipelined and 2.8 ms with each depth handed over after the one
#: before it finished; the key buffer moved in every pipelined round and in
#: none of the others (12 Nov 2026, outputs/metal-overnight-20261109/agents/
#: n4-decode/probes/draft_attn_round.py). At 4K rows waiting was 0.2 ms a round
#: slower (the copies are small and the overlap is what counts), at 32K rows
#: 0.2 ms faster. The buckets are powers of two, so this size makes the wait
#: start at the 64K-row bucket, where the copies cost a millisecond a round or
#: more on any Mac, and leaves the shorter ones as they were.
INPLACE_WAIT_BYTES = 128 << 20

#: Rollback: ``MTPLX_QWEN4_DRAFT_INPLACE_WAIT=0`` pipelines every depth again.
_INPLACE_WAIT_ENV_VAR = "MTPLX_QWEN4_DRAFT_INPLACE_WAIT"

_WAITS = {"depths": 0}


def _cache_bytes(layer: Any) -> int:
    kv = getattr(layer, "kv", layer)
    total = 0
    for owner, names in ((kv, ("keys", "values")), (layer, ("raw_keys", "pooled", "pooled_f32_t"))):
        for name in names:
            total += int(getattr(getattr(owner, name, None), "nbytes", 0) or 0)
    return total


def writes_wait(mtp_cache: Any, env: Any | None = None) -> bool:
    """True when the chain hands a depth to the GPU only after the depth
    before it finished, so the depth's cache writes land in place.

    The depth is still built while the last one runs; only its encoding
    waits. The arrays and their order are unchanged, so tokens, proposals and
    the generator stream are the same either way (class A).
    """

    if not mtp_cache:
        return False
    source = os.environ if env is None else env
    if str(source.get(_INPLACE_WAIT_ENV_VAR, "")).strip().lower() in {"0", "false", "no", "off"}:
        return False
    return sum(_cache_bytes(layer) for layer in mtp_cache) >= INPLACE_WAIT_BYTES


def note_wait() -> None:
    _WAITS["depths"] += 1


_DEPTH_GATE_ENV_VAR = "MTPLX_QWEN4_DRAFT_DEPTH_GATE"
# The largest probability of the first draft's distribution, by band: what a
# row of the gate's table is keyed by (``DepthGateTable``).
_DEPTH_GATE_BANDS = (0.25, 0.5, 0.75, 0.9, 0.97)


def depth_gate(env: Any | None = None) -> float | None:
    """A round's own choice of draft depth: its threshold, or None (off, the default).

    At draft depth 3 every round drafts three tokens and verifies four rows,
    and the third draft is accepted in about a quarter of the rounds (0.26 on
    the 2026-11-11 Flash-Next rows): most rounds pay a draft step and a verify
    row for a token they do not get. With a threshold the pipelined chain
    hands the GPU its first two drafts as before and every later draft only
    while the draft head has been sure enough so far: draft ``k + 2`` is
    issued when the product of the largest probabilities of the distributions
    of drafts ``1..k`` is at least the threshold. The host reads draft ``k``
    while the GPU runs draft ``k + 1``, so the choice costs no wait. A round
    that stops early verifies fewer rows (``graphbank.replay_fixed_m4_narrow``).

    On the real pack's trace of 11 November (859 rounds) all three drafts
    were accepted in 0.37 of the rounds whose first distribution was a point
    (0.97 and up) and in 0.18 to 0.22 of the others, against a break-even of
    0.31 for the third draft's step and row: the threshold that pays is 0.99.

    Exact in distribution, not per seed (class B). The choice reads the shape
    of distributions, never a sampled token's own probability, and the choice
    to attempt position ``j`` reads only what was known before draft ``j``'s
    token was drawn. So given what was committed before it every position is
    still produced by the unchanged accept test of a draft from its own
    distribution, or by a sample of the target row. (Dropping a draft because
    of ITS OWN probability would not be: the drafts that stay are then no
    longer draws from the distribution the accept test divides by.) The
    uniforms a round draws are the same; fewer of them are used, so the
    tokens of a seed differ from the ungated run's.

    ``observe`` runs the gate with a threshold of 0 (every draft is issued)
    and fills the table (``DepthGateTable``) a threshold is chosen from. Off
    until a row shows the gain: unset, empty, ``0`` or ``off``.
    """

    source = os.environ if env is None else env
    raw = str(source.get(_DEPTH_GATE_ENV_VAR, "")).strip().lower()
    if raw in {"", "0", "off", "false", "no"}:
        return None
    if raw == "observe":
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if 0.0 < value <= 1.0 else None


def top_probability(distribution: SparseDistribution) -> float:
    """The largest probability of ``distribution``: how sure the draft head
    was, whatever token is then drawn from it."""

    return float(np.max(distribution.probs)) / float(np.sum(distribution.probs))


class DepthGateTable:
    """What the gate saw in a request: rounds by the band of the largest
    probability of their first draft's distribution, the drafts each band
    issued and how many of its rounds had at least one, two, three drafts
    accepted. With ``observe``
    every round issues its full depth, and the table says what a threshold
    would have kept and lost."""

    def __init__(self, threshold: float, depth: int) -> None:
        self.threshold = float(threshold)
        self.depth = int(depth)
        self.rounds = 0
        self.stopped = 0
        self.bands: dict[str, dict[str, Any]] = {}
        self._band: dict[str, Any] | None = None

    @staticmethod
    def _label(probability: float) -> str:
        for edge in _DEPTH_GATE_BANDS:
            if probability < edge:
                return f"<{edge}"
        return f">={_DEPTH_GATE_BANDS[-1]}"

    def note_round(self, first_top_probability: float, issued: int, stopped: bool) -> None:
        band = self.bands.setdefault(
            self._label(float(first_top_probability)),
            {"rounds": 0, "issued": 0, "accepted_at_least": [0] * self.depth},
        )
        band["rounds"] += 1
        band["issued"] += int(issued)
        self.rounds += 1
        self.stopped += int(bool(stopped))
        self._band = band

    def note_accepted(self, accepted: int) -> None:
        """The accepted drafts of the round last noted (once per round)."""

        band, self._band = self._band, None
        if band is None:
            return
        for index in range(min(int(accepted), self.depth)):
            band["accepted_at_least"][index] += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "rounds": self.rounds,
            "stopped_early": self.stopped,
            "by_first_distribution_top_probability": {
                label: {**band, "accepted_at_least": list(band["accepted_at_least"])}
                for label, band in sorted(self.bands.items())
            },
        }


@dataclass(frozen=True)
class SampledChainPlan:
    """Request-bound view of the FR-Spec head's compact draft row."""

    head: Any
    ids_np: np.ndarray
    ids_mx: Any
    rows: int
    vocab_rows: int
    top_k: int
    temperature: float
    top_p: float
    # Row order is id order (the ranked table ``claim`` binds). A table kept
    # in another order (``draft_shortlist``) says so and the prediction orders
    # by the ids themselves.
    ascending: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "installed": True,
            "rows": int(self.rows),
            "vocab_rows": int(self.vocab_rows),
            "top_k": int(self.top_k),
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
        }


@lru_cache(maxsize=4)
def _vocabulary_ids(rows: int):
    import mlx.core as mx

    return mx.arange(rows, dtype=mx.uint32), np.arange(rows, dtype=np.int32)


def claim(rt: Any, draft_sampler: SamplerConfig) -> tuple[SampledChainPlan | None, str | None]:
    """Bind the chain to the projection the draft forward actually reads; ``(None, reason)`` if it cannot.

    Every refusal is a routing answer (the stock serial reader runs), never an
    error: this lane removes syncs, it does not own correctness.
    """

    routed = getattr(rt, "routed_moe_lane", False)
    if routed:
        from .kernels import launch_cuts
        if not launch_cuts.requested("sampled_draft_chain"):
            return None, "switch off"

    text = getattr(getattr(rt, "model", None), "language_model", None)
    if text is None:
        text = getattr(rt, "model", None)
    head = getattr(text, "_mtplx_frspec_draft_head", None)
    configured = getattr(text, "_mtplx_draft_lm_head", None)
    direct = bool(getattr(text, "_mtplx_uses_configured_draft_head", False))
    if head is None:
        if not direct or not hasattr(configured, "weight"):
            return None, "no_frspec_head"
        rows = vocab_rows = int(configured.weight.shape[0])
        ids, ids_np = _vocabulary_ids(rows)
    else:
        native = getattr(text, "_mtp_draft_head_logits", None)
        if getattr(native, "__self__", None) is not head and not (direct and configured is head):
            return None, "frspec_head_not_live"
        if not hasattr(head, "arm_prescatter_capture"):
            return None, "no_capture_surface"
        ids = getattr(head, "_ids", None)
        if ids is None:
            return None, "no_ranked_table"
        ids_np = getattr(head, "_host_ids", None)
        if ids_np is None:
            ids_np = np.asarray(ids, dtype=np.int64).reshape(-1)
            ascending = bool(np.all(ids_np[1:] > ids_np[:-1]))
        else:
            ascending = head._ascending_ids
        rows = int(ids_np.shape[0])
        if rows < 2 or not ascending:
            return None, "ranked_table_not_ascending"
        vocab_rows = int(getattr(head, "_vocab_rows", 0))
        if vocab_rows <= rows or int(ids_np[0]) < 0 or int(ids_np[-1]) >= vocab_rows:
            return None, "ranked_table_out_of_bounds"
    top_k = int(draft_sampler.top_k)
    if float(draft_sampler.temperature) <= 0.0 or top_k <= 0 or top_k > rows:
        return None, "not_a_sampled_top_k_draft"
    if (
        float(draft_sampler.presence_penalty) != 0.0
        or float(draft_sampler.frequency_penalty) != 0.0
    ):
        return None, "draft_penalties"
    plan = SampledChainPlan(
        head=head, ids_np=ids_np, ids_mx=ids, rows=rows, vocab_rows=vocab_rows, top_k=top_k,
        temperature=float(draft_sampler.temperature), top_p=float(draft_sampler.top_p),
    )
    proofs = getattr(rt, "kernel_proofs", None) if routed else None
    if proofs is not None:
        # Compare the queued reader's support and probabilities with the serial reader,
        # including for the native sampler on an FP16 head. Every real pick is still confirmed.
        import mlx.core as mx
        from .kernels.first_use import Mismatch
        source = configured if head is None else head.head
        dtype = getattr(getattr(source, "scales", None), "dtype", mx.float32)

        def check_distribution():
            from .fast_sampling import sparse_distribution_from_mlx_logits_relaxed_ties

            direct_plan = replace(plan, head=None)
            row = mx.random.normal((rows,), key=mx.random.key(43)).astype(dtype)
            local, vals, probs = device_support(direct_plan, row)
            got = host_distribution(plan, np.asarray(local), np.asarray(vals), np.asarray(probs))
            want = sparse_distribution_from_mlx_logits_relaxed_ties(row, draft_sampler)
            from .fast_sampling import _metal_topk_sampler_enabled

            if got is None or want is None or not np.array_equal(got.token_ids, ids_np[want.token_ids]):
                return None, Mismatch("queued draft distribution differs from the serial reader")
            probs_ok = (
                bool(np.allclose(got.probs, want.probs, rtol=1e-4, atol=1e-5))
                if _metal_topk_sampler_enabled()
                else bool(np.array_equal(got.probs, want.probs))
            )
            if not probs_ok:
                return None, Mismatch("queued draft distribution differs from the serial reader")
            return True, None

        table_identity = getattr(head, "_ranked_digest", None)
        if head is not None and table_identity is None:
            from hashlib import sha256
            table_identity = sha256(memoryview(ids_np)).hexdigest()
        shape = [rows, vocab_rows, top_k, plan.temperature, plan.top_p, str(dtype), table_identity]
        _, why = proofs.verdict("sampled_draft_chain", shape, check_distribution)
        if why is not None:
            return None, why
    if head is not None:
        head.arm_prescatter_capture(True)
    return plan, None


def claim_full(rt: Any, draft_sampler: SamplerConfig) -> tuple[SampledChainPlan | None, str | None]:
    """The chain on the full draft head, for a request the compact-table guard
    moved off the table (``mtplx/compact_vocab_guard.py``); ``(None, reason)``
    leaves those rounds on the stock serial reader.

    The draft forward then reads ``_mtplx_frspec_saved_head``, the head the
    table was cut from: a full-domain row the chain reads directly, as it does
    for a configured head without a table. Its queued reader is checked against
    the serial one once per Mac, on its own shape.
    """

    if getattr(rt, "routed_moe_lane", False):
        from .kernels import launch_cuts
        if not launch_cuts.requested("sampled_draft_chain"):
            return None, "switch off"
    text = getattr(getattr(rt, "model", None), "language_model", None)
    if text is None:
        text = getattr(rt, "model", None)
    full = getattr(text, "_mtplx_frspec_saved_head", None)
    if full is None or not hasattr(full, "weight"):
        return None, "no_full_head"
    rows = vocab_rows = int(full.weight.shape[0])
    ids, ids_np = _vocabulary_ids(rows)
    top_k = int(draft_sampler.top_k)
    if float(draft_sampler.temperature) <= 0.0 or top_k <= 0 or top_k > rows:
        return None, "not_a_sampled_top_k_draft"
    if float(draft_sampler.presence_penalty) != 0.0 or float(draft_sampler.frequency_penalty) != 0.0:
        return None, "draft_penalties"
    plan = SampledChainPlan(
        head=None, ids_np=ids_np, ids_mx=ids, rows=rows, vocab_rows=vocab_rows, top_k=top_k,
        temperature=float(draft_sampler.temperature), top_p=float(draft_sampler.top_p),
    )
    proofs = getattr(rt, "kernel_proofs", None) if getattr(rt, "routed_moe_lane", False) else None
    if proofs is not None:
        import mlx.core as mx
        from .kernels.first_use import Mismatch
        dtype = getattr(getattr(full, "scales", None), "dtype", mx.float32)

        def check_distribution():
            from .fast_sampling import sparse_distribution_from_mlx_logits_relaxed_ties

            row = mx.random.normal((rows,), key=mx.random.key(43)).astype(dtype)
            local, vals, probs = device_support(plan, row)
            got = host_distribution(plan, np.asarray(local), np.asarray(vals), np.asarray(probs))
            want = sparse_distribution_from_mlx_logits_relaxed_ties(row, draft_sampler)
            from .fast_sampling import _metal_topk_sampler_enabled

            if got is None or want is None or not np.array_equal(got.token_ids, ids_np[want.token_ids]):
                return None, Mismatch("queued draft distribution differs from the serial reader")
            probs_ok = (
                bool(np.allclose(got.probs, want.probs, rtol=1e-4, atol=1e-5))
                if _metal_topk_sampler_enabled()
                else bool(np.array_equal(got.probs, want.probs))
            )
            if not probs_ok:
                return None, Mismatch("queued draft distribution differs from the serial reader")
            return True, None

        shape = [rows, vocab_rows, top_k, plan.temperature, plan.top_p, str(dtype), "full-head"]
        _, why = proofs.verdict("sampled_draft_chain", shape, check_distribution)
        if why is not None:
            return None, why
    return plan, None


def release(plan: SampledChainPlan | None) -> None:
    if plan is not None and plan.head is not None:
        plan.head.arm_prescatter_capture(False)


def _compact_row(plan: SampledChainPlan, draft_logits: Any) -> Any:
    stashed = draft_logits if plan.head is None else plan.head.take_prescatter_row(draft_logits)
    if stashed is None:
        raise RuntimeError(
            "the FR-Spec head did not capture a pre-scatter row for this draft step"
        )
    row = stashed.reshape(-1)
    if int(row.shape[0]) != plan.rows:
        raise RuntimeError(
            f"pre-scatter row is {int(row.shape[0])} wide, expected {plan.rows}"
        )
    return row


def device_support(plan: SampledChainPlan, draft_logits: Any) -> tuple[Any, Any, Any]:
    """Lazy ``(cand_local [k], cand_vals [k], cand_probs [k])`` of one draft step.

    The same three arrays, from the same expressions, that the serial
    relaxed-tie reader evaluates -- on the compact row.
    """

    return row_support(plan, _compact_row(plan, draft_logits))


def row_support(plan: SampledChainPlan, row: Any) -> tuple[Any, Any, Any]:
    """The sampled proposal reader on the producing head's compact row."""
    import mlx.core as mx
    from .fast_sampling import _metal_topk_can_serve, selected_top_k

    row = row.reshape(-1)
    k = int(plan.top_k)
    if _metal_topk_can_serve(row, k):
        from .kernels import metal_topk_logprobs

        cand_local, cand_lp, cand_vals = (
            leaf.reshape(-1)
            for leaf in metal_topk_logprobs.fused_topk_logprobs_with_logits(
                row, k, temperature=float(plan.temperature)
            )
        )
        _PICK["supports"] += 1
        return cand_local, cand_vals, mx.exp(cand_lp)
    # The k best by selection: the arrays the sort returns, in its order,
    # without sorting the row (``kernels/topk_select``, class A, checked
    # against the statements below on its first row here).
    picked = selected_top_k(row, k, plan.temperature)
    if picked is not None:
        scaled, cand_local, cand_vals = (leaf.reshape(-1) for leaf in picked)
        _PICK["supports"] += 1
    else:
        scaled = row.astype(mx.float32) * (1.0 / float(plan.temperature))
        cand_local = mx.argpartition(-scaled, kth=k - 1, axis=-1)[:k]
        cand_vals = mx.take(scaled, cand_local)
    log_total = mx.logsumexp(scaled, axis=-1, keepdims=True)
    cand_probs = mx.exp(cand_vals - log_total)
    return cand_local, cand_vals, cand_probs


def device_predict(
    plan: SampledChainPlan,
    cand_local: Any,
    cand_vals: Any,
    cand_probs: Any,
    uniform: Any,
) -> Any:
    """Lazy float32 prediction of :func:`host_pick` for this step: a real token id.

    Value-descending nucleus filter, id-ascending cdf, right-sided search.  A
    prediction only: the host confirms it against its own float64 pick.
    """

    import mlx.core as mx

    k = int(plan.top_k)
    picked = _pick_in_one_launch(plan, cand_local, cand_vals, cand_probs, uniform)
    if picked is not None:
        return picked
    order = mx.argsort(-cand_vals)
    probs_sorted = mx.take(cand_probs, order)
    local_sorted = mx.take(cand_local, order)
    if 0.0 < float(plan.top_p) < 1.0:
        cumulative_before = mx.cumsum(probs_sorted) - probs_sorted
        probs_sorted = mx.where(
            cumulative_before < float(plan.top_p), probs_sorted, 0.0
        )
    by_id = mx.argsort(
        local_sorted if plan.ascending else mx.take(plan.ids_mx, local_sorted)
    )
    local_by_id = mx.take(local_sorted, by_id)
    probs_by_id = mx.take(probs_sorted, by_id)
    cdf = mx.cumsum(probs_by_id)
    cdf = cdf / cdf[-1]
    pick = mx.minimum(mx.sum(cdf <= uniform), k - 1)
    return mx.take(plan.ids_mx, mx.take(local_by_id, pick))


# The prediction in one launch.
#
# ``device_predict`` above is about twenty-five launches on twenty numbers (two
# sorts, gathers, two scans). The kernel below is the same rule in one thread:
# rank the candidates by value descending and token id ascending (the host's
# order), keep each while the mass before it is below top-p, lay the kept mass
# out by token id and let the uniform pick.
# It is a prediction like the statements it stands in for: the host's float64
# pick stays the authority and a disagreement cuts the chain, so no token can
# change. It serves after agreeing with the host's pick on a table of cases on
# this GPU; otherwise the statements serve.

_PICK_SOURCE = """
    // Ranks are a permutation for finite values and distinct ids; the
    // arrays start defined so that anything else still reads in bounds.
    uint ident[TOP];
    uint by_value[TOP];
    float mass[TOP];
    uint place[TOP];
    for (uint i = 0; i < TOP; ++i) {
        ident[i] = (uint)ids[(uint)cand_local[i]];
        by_value[i] = i;
        mass[i] = 0.0f;
        place[i] = ident[i];
    }
    for (uint i = 0; i < TOP; ++i) {
        const float value = cand_vals[i];
        uint rank = 0;
        for (uint j = 0; j < TOP; ++j) {
            const float other = cand_vals[j];
            rank += (other > value || (other == value && ident[j] < ident[i])) ? 1u : 0u;
        }
        by_value[min(rank, TOP - 1u)] = i;
    }
    float kept[TOP];
    float before = 0.0f;
    const float cut = top_p[0];
    for (uint r = 0; r < TOP; ++r) {
        const uint i = by_value[r];
        const float p = cand_probs[i];
        kept[i] = before < cut ? p : 0.0f;
        before += p;
    }
    float total = 0.0f;
    for (uint i = 0; i < TOP; ++i) {
        uint rank = 0;
        for (uint j = 0; j < TOP; ++j) {
            rank += ident[j] < ident[i] ? 1u : 0u;
        }
        rank = min(rank, TOP - 1u);
        place[rank] = ident[i];
        mass[rank] = kept[i];
        total += kept[i];
    }
    const float u = uniform[0];
    float running = 0.0f;
    uint pick = 0;
    for (uint i = 0; i < TOP; ++i) {
        running += mass[i];
        if (running / total <= u) {
            pick = i + 1;
        }
    }
    pick = min(pick, TOP - 1u);
    token[0] = (int)place[pick];
"""

_PICK: dict[str, Any] = {"kernels": {}, "verdict": {}, "served": 0, "supports": 0}


def launch_report() -> dict[str, Any]:
    """Process totals: draft reads whose support came from the selection
    kernels, predictions made in one launch, and why the one-launch pick is
    off where its probe failed."""

    failed = sorted({why for why in _PICK["verdict"].values() if why})
    return {
        "supports_by_selection": int(_PICK["supports"]),
        "picks_in_one_launch": int(_PICK["served"]),
        "pick_off_reason": "; ".join(failed) or None,
        "depths_waited_for_in_place_writes": int(_WAITS["depths"]),
    }


# The launch-cut switch turns it off like any cut ("0", or "a,-draft_pick").
_PICK_OFF_TOKENS = frozenset({"0", "off", "none", "false", "no", "-draft_pick"})


def _pick_kernel(k: int):
    import mlx.core as mx

    kernel = _PICK["kernels"].get(k)
    if kernel is None:
        kernel = _PICK["kernels"][k] = mx.fast.metal_kernel(
            name=f"mtplx_draft_pick_k{k}",
            input_names=["cand_local", "cand_vals", "cand_probs", "ids", "uniform", "top_p"],
            output_names=["token"],
            header=f"constant constexpr uint TOP = {k}u;\n",
            source=_PICK_SOURCE,
        )
    return kernel


def _pick_launch(
    plan: SampledChainPlan, cand_local: Any, cand_vals: Any, cand_probs: Any, uniform: Any
) -> Any:
    import mlx.core as mx

    nucleus = float(plan.top_p) if 0.0 < float(plan.top_p) < 1.0 else 2.0
    (token,) = _pick_kernel(int(plan.top_k))(
        inputs=[
            cand_local,
            cand_vals,
            cand_probs,
            plan.ids_mx,
            mx.array(uniform, dtype=mx.float32).reshape(1),
            mx.array([nucleus], dtype=mx.float32),
        ],
        grid=(1, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.int32],
    )
    return token


def _pick_probe(plan: SampledChainPlan) -> str | None:
    """The kernel against the host's pick on seeded candidate sets; None when they agree.

    The cases use a table of their own, in no particular id order, so the
    verdict is about the kernel and this GPU, not about the plan's table.
    """

    import mlx.core as mx

    k = int(plan.top_k)
    rng = np.random.default_rng(20261111)
    table = rng.permutation(4 * max(64, 4 * k))[: max(64, 4 * k)].astype(np.int64)
    plan = replace(
        plan,
        ids_np=table,
        ids_mx=mx.array(table).astype(plan.ids_mx.dtype),
        rows=int(table.shape[0]),
        ascending=False,
    )
    for case in range(48):
        local = rng.choice(plan.rows, size=k, replace=False)
        vals = rng.normal(0.0, 2.5, size=k).astype(np.float32)
        if case % 4 == 0:
            vals[1:4] = vals[1]  # equal values: the lower row comes first
        probs = np.exp(vals.astype(np.float64) - np.logaddexp.reduce(vals.astype(np.float64)) - 0.01)
        probs = probs.astype(np.float32)
        distribution = host_distribution(plan, local, vals, probs)
        if distribution is None:
            return "no distribution for a probe case"
        # A uniform in the middle of a token's interval: no rounding edge in play.
        edges = np.concatenate(([0.0], np.cumsum(distribution.probs) / np.sum(distribution.probs)))
        slot = int(rng.integers(0, len(edges) - 1))
        uniform = float((edges[slot] + edges[slot + 1]) / 2.0)
        want = host_pick(distribution, uniform)
        got = _pick_launch(
            plan,
            mx.array(local.astype(np.uint32)),
            mx.array(vals),
            mx.array(probs),
            mx.array(uniform, dtype=mx.float32),
        )
        if int(got.item()) != int(want):
            return f"case {case}: kernel picked {int(got.item())}, the host {int(want)}"
    return None


def _pick_in_one_launch(
    plan: SampledChainPlan, cand_local: Any, cand_vals: Any, cand_probs: Any, uniform: Any
) -> Any:
    """The predicted token by the kernel, or None when the statements serve."""

    raw = os.environ.get("MTPLX_QWEN4_LAUNCH_CUTS")
    if raw and any(token.strip().lower() in _PICK_OFF_TOKENS for token in raw.split(",")):
        return None
    key = (int(plan.top_k), str(plan.ids_mx.dtype), float(plan.top_p))
    verdict = _PICK["verdict"].get(key)
    if verdict is None:
        try:
            why = _pick_probe(plan)
        except Exception as exc:  # noqa: BLE001 - a probe that cannot run leaves the statements serving
            why = f"probe raised {type(exc).__name__}: {exc}"
        verdict = _PICK["verdict"][key] = "" if why is None else str(why)
        if verdict:
            print(f"[mtplx] one-launch draft pick off, the statements serve: {verdict}", flush=True)
    if verdict:
        return None
    _PICK["served"] += 1
    return _pick_launch(plan, cand_local, cand_vals, cand_probs, uniform)


def host_distribution(
    plan: SampledChainPlan,
    cand_local: np.ndarray,
    cand_vals: np.ndarray,
    cand_probs: np.ndarray,
) -> SparseDistribution | None:
    """The serial relaxed-tie reader's host arithmetic, on compact-row candidates.

    Local rows are mapped to real token ids BEFORE the deterministic
    ``(value desc, id asc)`` sort, as ``qwen4_draft_k20_prescatter`` does, so
    the order imposed is the order the full-vocabulary builder would impose.
    ``None`` on a row with no finite positive mass (the caller falls back to
    the stock reader, which raises the shipped non-finite-logits error).
    """

    token_ids = plan.ids_np[np.asarray(cand_local, dtype=np.int64).reshape(-1)]
    values = np.asarray(cand_vals, dtype=np.float32).reshape(-1)
    probs = np.asarray(cand_probs, dtype=np.float64).reshape(-1)
    order = np.lexsort((token_ids, -values))
    token_ids = token_ids[order]
    probs = probs[order]
    if 0.0 < float(plan.top_p) < 1.0:
        cumulative_before = np.concatenate(([0.0], np.cumsum(probs[:-1])))
        probs = np.where(cumulative_before < float(plan.top_p), probs, 0.0)
    else:
        vals64 = values[order].astype(np.float64)
        vals64 -= np.max(vals64)
        probs = np.exp(vals64)
        probs /= np.sum(probs)
    keep = probs > 0
    kept_ids = token_ids[keep]
    kept_probs = probs[keep]
    total = kept_probs.sum()
    if not np.isfinite(total) or total <= 0:
        return None
    by_id = np.argsort(kept_ids)
    return SparseDistribution(
        kept_ids[by_id], kept_probs[by_id] / total, int(plan.vocab_rows)
    )


def host_pick(distribution: SparseDistribution, uniform: float) -> int:
    """``Generator.choice(ids, p=probs)`` given the one uniform it would draw.

    NumPy's weighted choice is ``cdf = p.cumsum(); cdf /= cdf[-1];
    idx = cdf.searchsorted(rng.random(), side="right")``.
    """

    cdf = np.cumsum(distribution.probs)
    cdf /= cdf[-1]
    index = int(np.searchsorted(cdf, float(uniform), side="right"))
    index = min(index, int(distribution.token_ids.shape[0]) - 1)
    return int(distribution.token_ids[index])


def serial_read(
    plan: SampledChainPlan,
    draft_logits: Any,
    uniform: float,
) -> tuple[int, SparseDistribution | None]:
    """One serial draft read on the compact row (the chain's parent and fallback)."""

    import mlx.core as mx

    cand_local, cand_vals, cand_probs = device_support(plan, draft_logits)
    mx.eval(cand_local, cand_vals, cand_probs)
    distribution = host_distribution(
        plan,
        np.asarray(cand_local),
        np.asarray(cand_vals),
        np.asarray(cand_probs),
    )
    if distribution is None:
        return -1, None
    return host_pick(distribution, uniform), distribution
