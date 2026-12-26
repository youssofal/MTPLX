"""Top-p, top-k and min-p for the round decided on the GPU: each law row's kept set, found on the device.

The device round (``round.py``) draws, accepts and resamples from law rows ``y`` with ``law =
softmax(y)``, skipping every entry that is ``-inf``. A client's top-p, top-k or min-p (a "filtered
sampler") is a law of the same kind: the tempered softmax restricted to a kept set and
renormalised. So the round serves it unchanged once each row's excluded entries are ``-inf``:
the race, the ratio test and the residual all read the masked row and its log-sum-exp, and the
ratio rule is exact for any target law (``round.py``'s docstring). This module finds the kept set.

The kept set is the product's own (``mtplx.sampling.apply_top_p_top_k`` on the float64 tempered
softmax, then ``min_p`` on the shaped law, the order ``generation.ClientControlledDraw`` documents).
Order the vocabulary by probability, highest first, exact ties by the lower id
(``deterministic_top_k_order``): top-k keeps the first ``k``; top-p keeps every entry whose mass
before it, in that order, is below ``top_p`` (so the entry that crosses ``top_p`` is kept); both keep
the shorter of the two prefixes; min-p keeps entries at or above ``max + T ln(min_p)``
(``ClientControlledDraw.rows``'s float32 floor). The device orders by score (the rows before the
temperature), which is the host's probability order: the select step refuses a cutoff where two distinct
scores could round to the same float64 probability, including an underflowing tail.

How, per row, with no sort of the vocabulary:

1. ``xmax``: each chunk's largest score.
2. ``bins``: each entry's distance below the row's largest score, in nats of the tempered law, in
   bins of an eighth of a nat (256 bins, 32 nats; farther entries share the last bin), and a
   float32 estimate of its mass as a 40-bit fixed-point integer, summed per chunk and bin with
   integer atomics (associative: the same sums every run).
3. ``cut``: per row, the bins summed and walked from the top: the bin of the k-th entry and the
   bins where the mass can cross ``top_p`` within the estimate's error (2**-17 of the total).
   Earlier bins are kept, later bins dropped; the entries of the boundary bins are the
   candidates (at most ``CAP``).
4. ``gather``: the candidates' scores and ids, and two exact sums per chunk: the mass of the whole
   row and of the entries above the candidates.
5. ``select``: the candidates sorted (score down, id up), their exact masses walked from the
   exact mass above them: the k-th, the top-p crossing, the shorter prefix, and its last entry,
   the boundary (score, id).
6. ``mask``: each law row with every entry after the boundary, or under the min-p floor, set to
   ``-inf``, and its chunk stats (max, sum-exp) as ``round.law_rows`` writes them.

"Exact" masses: ``exp(-(max - x) / T)`` in float-float arithmetic. Each lane sums these masses
before conversion to units of 2**-60. Chunk totals are summed in 21-bit limbs, so the cumulative masses
are within 2**-38 of the total of the true ones. The host's float64 masses are within
``(4 |max| / T + V + 512) * 2**-52`` of the total of the true ones (each entry's argument rounded
at the scale of ``|x| / T``, the running sum rounded once per entry). The select step certifies an
entry kept only when its mass before it is below ``top_p`` by more than both errors together, and
dropped only when above by as much; a crossing within that margin (about 2**-34 of the total on a
200,058-entry row; never met in 600 real rows of this model at top_p 0.9 to 0.99, where a margin of
2**-26 already decides every row), or boundary bins holding more than ``CAP`` entries, gets a status
instead of a decision and that round is decided on the host with the host's own float64 law
(counted ``decision.host.filter_boundary`` and ``decision.host.filter_overflow``). So every row
decided here has the host's kept set; within it the law is the device round's float32 law, as for
every other sampled round. Draft rows (a proposal law, which the ratio rule leaves free) use the
same kept set where it is decided and keep every entry where it is not.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import numpy as np

from mtplx.metal_files import metal_beside
from .. import launch_limits
from .round import CHUNK, PER_THREAD, THREADS, _chunks, _const

_METAL = metal_beside(__file__)

#: Bins of the distance below the row's largest score, and bins per nat of the tempered law.
BINS = 256
BINS_PER_NAT = 8
#: Candidates one row's select sorts in threadgroup memory (16 KB of 64-bit keys).
CAP = 2048
#: The float32 estimate's error, as a right shift of the row's total (2**-17 of it): each float32
#: mass is within about (1 + d) * 2**-21.4 of its value at distance d, and the masses weighted by
#: distance sum to at most ln V of the total. It only places the candidates; the select step
#: checks the placement with the exact masses.
COARSE_SHIFT = 17
#: Entries this many nats or more below the maximum weigh 0 in the exact sums (under 2**-62 each).
MASS_NATS = 43
#: The device's own error in the exact cumulative masses, as a share of the total (2**-38).
DEVICE_ERROR = 2.0 ** -38

STATUS_OK = 0
STATUS_BOUNDARY = 2  # the crossing lies within the error margin of top_p: the host decides this round
STATUS_GROUP = 4  # this GPU cannot run the filter pipeline
STATUS_OVERFLOW = 3  # the boundary bins hold more than CAP entries: the host decides this round

REFUSALS = {STATUS_BOUNDARY: "filter_boundary", STATUS_OVERFLOW: "filter_overflow",
            STATUS_GROUP: "filter_threadgroup"}


class FilterRefused(Exception):
    """A single target draw needs the host's filtered law."""

    def __init__(self, status):
        super().__init__(REFUSALS[status])
        self.reason = REFUSALS[status]


#: Filter words (``words``): top-p as a 64-bit fraction (low, high), top-p on, top-k, min-p on,
#: the min-p floor's float32 bits, 1/T as a float-float (high, low float32 bits).
WORDS = 8

_COMMON = (f"#define BINS {BINS}u\n#define BINS_PER_NAT {BINS_PER_NAT}u\n#define CAP {CAP}u\n"
           f"#define COARSE_SHIFT {COARSE_SHIFT}ul\n#define MASS_NATS {MASS_NATS}.0f\n") + _METAL["_COMMON"]

_XMAX = _METAL["_XMAX"]

_BINS = _METAL["_BINS"]

# One threadgroup of BINS threads per row. cut[row * 16 + ...] (uint32 words):
#   0 lo bin  1 hi bin  2 entries above lo  3 candidates  4,5 estimated mass above lo  6,7 estimated total
#   8,9 estimated target  10,11 estimate's bound  12 k  13 status  14 no cut (keep every entry)  15 top_p on
_CUT = _METAL["_CUT"]

# Candidates' scores and ids, and per chunk the exact sums (21-bit limbs) of the whole row's mass and of the
# entries above the candidates. Deterministic per-chunk offsets from _CUT eliminate global atomics and init_value=0.
_GATHER = _METAL["_GATHER"]

# One threadgroup per row: the candidates sorted (score down, id up), their exact masses walked from the exact
# mass above them; bound[row * 4 + ...] = boundary score bits, boundary id, status, kept count.
_SELECT = _METAL["_SELECT"]

# The masked law rows and their chunk stats, as round._STATS writes them: (max, sum exp(y - max)).
_MASK = _METAL["_MASK"]

_LSE_MERGE = r"""
inline float2 nk_lse_merge(float2 a, float2 b) {
    if (a.x == -INFINITY) return b;
    if (b.x == -INFINITY) return a;
    float m = metal::max(a.x, b.x);
    return float2(m, a.y * metal::exp(a.x - m) + b.y * metal::exp(b.x - m));
}
"""

# Only a reached row may send a decision to the host. A later speculative
# row depends on today's proposal, so restarting the whole round on its
# refusal would condition the earlier output on that proposal.
_MERGE = r"""
    uint i = thread_position_in_grid.x;
    if (i >= sizes[0]) return;
    int v = packet[i];
    if (packet[1] == 0) {
        uint n = uint(packet[0]);
        for (uint r = 0; r <= n; ++r) {
            uint s = bound[r * 4 + 2];
            if (s) {
                if (i == 0u) v = int(r);
                else if (i == 1u) v = int(s);
                else if (i >= 2u + r && i < 2u + sizes[1]) v = -1;
                break;
            }
        }
    }
    merged[i] = v;
"""

# Both components of the masses used in the chunk sums, for the accuracy gate.
_PROBE = r"""
    uint i = thread_position_in_grid.x;
    uint N = sizes[0];
    if (i >= N) return;
    float2 m = nk_exact_mass(values[0], values[1 + i], as_type<float>(words[6]), as_type<float>(words[7]), etab);
    out[2 * i] = m.x;
    out[2 * i + 1] = m.y;
"""


def _template():
    return [("THREADS", THREADS), ("PER_THREAD", PER_THREAD)]


@lru_cache(maxsize=None)
def _kernel(name):
    specs = {
        "xmax": (["scores", "params", "sizes"], ["xmax", "capped"], _XMAX, False),
        "bins": (["scores", "params", "xmax", "words", "sizes"], ["hist"], _BINS, False),
        "cut": (["hist", "words", "sizes"], ["cut", "chunk_off"], _CUT, False),
        "gather": (["scores", "params", "xmax", "cut", "chunk_off", "words", "etab", "sizes"], ["cand", "sums"],
                   _GATHER, False),
        "select": (["cand", "cut", "sums", "params", "xmax", "words", "etab", "sizes"], ["bound"], _SELECT, False),
        "mask": (["scores", "law", "params", "xmax", "bound", "words", "sizes"], ["out", "stats"], _MASK, False),
        "merge": (["packet", "bound", "sizes"], ["merged"], _MERGE, False),
        "probe": (["values", "words", "etab", "sizes"], ["out"], _PROBE, False),
    }
    inputs, outputs, source, atomic = specs[name]
    header = "" if name == "merge" else _COMMON + (_LSE_MERGE if name == "mask" else "")
    return launch_limits.kernel(name=f"mtplx_inkling_nucleus_{name}", input_names=inputs, output_names=outputs,
                                source=source, header=header, atomic_outputs=atomic, probe_group=True)


@lru_cache(maxsize=None)
def _etab_values():
    """exp(-a) for a = 0..43 and exp(-b/256) for b = 0..255, each as a float32 pair (high, low)."""
    v = np.concatenate([np.exp(-np.arange(44, dtype=np.float64)), np.exp(-np.arange(256, dtype=np.float64) / 256.0)])
    hi = v.astype(np.float32)
    lo = (v - hi.astype(np.float64)).astype(np.float32)
    return np.stack([hi, lo], axis=1)


@lru_cache(maxsize=1)
def _etab():
    # The round's recorder pins constants returned by _const.
    return _const(_etab_values().tolist(), mx.float32)


def _bits(value):
    return int(np.array([value], np.float32).view(np.uint32)[0])


def words(*, top_p=1.0, top_k=0, min_p=0.0, temperature=1.0):
    """The request's filter as ``WORDS`` uint32 words (a request constant): ``top_p`` as a 64-bit fraction
    (floor; exact for a float64 ``top_p``) and whether it is on, ``top_k`` (0: off), whether min-p is on and its
    floor (the float32 at or above ``T ln(min_p)``, the test ``ClientControlledDraw.rows`` makes), and 1/T as a
    float-float (two float32), for the exact masses."""
    p_on = 0 < float(top_p) < 1.0
    p64 = int(float(top_p) * 2.0 ** 64) if p_on else 0
    k = min(max(int(top_k or 0), 0), 0xFFFFFFFF)
    t = float(temperature or 0.0)
    m_on = t > 0 and float(min_p or 0.0) > 0
    floor_bits = 0
    if m_on:
        floor = t * float(np.log(float(min_p)))
        floor32 = np.float32(floor)
        if float(floor32) < floor:
            floor32 = np.nextafter(floor32, np.float32(np.inf))
        floor_bits = _bits(floor32)
    inv = 1.0 / t if t > 0 else 1.0
    ih = np.float32(inv)
    il = np.float32(inv - float(ih))
    return [p64 & 0xFFFFFFFF, (p64 >> 32) & 0xFFFFFFFF, int(p_on), k, int(m_on), floor_bits, _bits(ih), _bits(il)]


def active(*, top_p=1.0, top_k=0, min_p=0.0, temperature=1.0):
    """Whether a sampled request's top-p or top-k changes its law (top-p below 1, top-k above 0)."""
    return float(temperature or 0.0) > 0 and (0 < float(top_p) < 1.0 or int(top_k or 0) > 0)


def request_words(sampler, *, min_p=None):
    """One array per sampled request with a vocabulary cut. Min-p alone uses the existing floor."""
    p, k, t = sampler.top_p, sampler.top_k, sampler.temperature
    if not active(top_p=p, top_k=k, temperature=t):
        return None
    return mx.array(words(top_p=p, top_k=k, temperature=t,
                          min_p=sampler.min_p if min_p is None else min_p), mx.uint32)


def filtered(scores, law, params, filter_words, *, store_cap=False):
    """Masked law rows, their chunk stats and each row's boundary (lazy).

    ``scores`` (R, V) the rows ``law`` was made from (any float dtype); ``law`` (R, V) float32 the law rows
    (``round.law_rows`` with ``write``); ``params`` the (2R,) float32 law parameters (scale and cap per row,
    ``round.law_params``); ``filter_words`` a (``WORDS``,) uint32 array (``words``). Returns (law (R, V) float32,
    stats (R, C, 2) float32, bound (R, 4) uint32): ``bound[:, 2]`` is each row's status (``STATUS_OK``,
    ``STATUS_BOUNDARY``, ``STATUS_OVERFLOW``; a row not decided here keeps every entry) and ``bound[:, 3]``
    the entries its top-p and top-k keep.
    """
    try:
        return _filtered(scores, law, params, filter_words, store_cap)
    except launch_limits.GroupRefused:
        from .round import law_rows

        # A drafter can use the whole row as q. A target must take the host.
        unmasked, stats = law_rows(scores, params=params)
        bound = mx.broadcast_to(_const([0, 0, STATUS_GROUP, 0], mx.uint32), (scores.shape[0], 4))
        return unmasked, stats, bound


def _filtered(scores, law, params, filter_words, store_cap):
    rows, vocab = scores.shape
    chunks = _chunks(vocab)
    sizes = _const([vocab, chunks], mx.uint32)
    etab = _etab()
    grid = (chunks * THREADS, rows, 1)
    tg = (THREADS, 1, 1)
    t = _template()
    xmax, capped = _kernel("xmax")(inputs=[scores, params, sizes], template=[*t, ("STORE_CAP", store_cap)],
                                   grid=grid, threadgroup=tg, output_shapes=[(rows, chunks, 2),
                                   (rows, vocab) if store_cap else (1,)], output_dtypes=[mx.float32, mx.float32])
    # The drafter's soft cap is expensive over a full vocabulary. Compute it
    # once when finding the maximum and reuse those same bits in each pass.
    keys = capped if store_cap else scores
    key_template = [*t, ("PRE_CAPPED", store_cap)]
    (hist,) = _kernel("bins")(inputs=[keys, params, xmax, filter_words, sizes], template=key_template,
                              grid=grid, threadgroup=tg, output_shapes=[(rows, chunks, BINS, 3)],
                              output_dtypes=[mx.uint32])
    cut, chunk_off = _kernel("cut")(inputs=[hist, filter_words, sizes], template=t, grid=(BINS * rows, 1, 1),
                                    threadgroup=(BINS, 1, 1), output_shapes=[(rows, 16), (rows, chunks)],
                                    output_dtypes=[mx.uint32, mx.uint32])
    cand, sums = _kernel("gather")(
        inputs=[keys, params, xmax, cut, chunk_off, filter_words, etab, sizes], template=key_template,
        grid=grid, threadgroup=tg, output_shapes=[(rows, CAP, 2), (rows, chunks, 6)],
        output_dtypes=[mx.uint32] * 2)
    (bound,) = _kernel("select")(inputs=[cand, cut, sums, params, xmax, filter_words, etab, sizes], template=t,
                                 grid=(THREADS * rows, 1, 1), threadgroup=tg, output_shapes=[(rows, 4)],
                                 output_dtypes=[mx.uint32])
    out, stats = _kernel("mask")(inputs=[keys, law if law is not None else keys, params, xmax, bound, filter_words, sizes],
                                 template=[*key_template, ("HAVE_LAW", law is not None)], grid=grid,
                                 threadgroup=tg, output_shapes=[(rows, vocab), (rows, chunks, 2)],
                                 output_dtypes=[mx.float32, mx.float32])
    return out, stats, bound


def merge_status(packet, bound, rows):
    """The packet with the rows' filter status merged (``_MERGE``)."""
    n = int(packet.shape[0])
    try:
        (merged,) = _kernel("merge")(inputs=[packet, bound, _const([n, rows], mx.uint32)], template=[],
                                     grid=(-(-n // 32) * 32, 1, 1), threadgroup=(32, 1, 1),
                                     output_shapes=[(n,)], output_dtypes=[mx.int32])
    except launch_limits.GroupRefused:
        # This is a pipeline refusal, independent of the drafts. The host
        # may start at row zero. Keep the existing invalid-logit status.
        status = mx.where(packet[1:2] == STATUS_OK, _const([STATUS_GROUP], mx.int32), packet[1:2])
        return mx.concatenate([_const([0], mx.int32), status, packet[2:]])
    return merged


def warm(draft_dtype):
    """Build the filtered pipelines on synthetic scores before the first client uses them."""
    from . import round as rnd

    # Enough chunks for the same buffer address spaces as a production row.
    # Nine rows also compile the decision used for wider filtered copy panels.
    scores = mx.zeros((9, 16384), mx.float32)
    filters = mx.array(words(top_p=0.95), mx.uint32)
    proposal, stats, boundary = rnd.sampled_rows(scores[:1].astype(draft_dtype), temperature=1.0,
                                                  cap=30.0, filters=filters)
    mx.eval(proposal, stats, boundary)
    mx.eval(rnd.draw_checked(scores[:1], position=1, seed=29, filters=filters),
            rnd.decide(scores, mx.arange(8, dtype=mx.int32), position=1, seed=29, filters=filters))


# ---------------------------------------------------------------- tests
def exact_masses(xm, values, *, temperature):
    """Device masses before their chunk sum, expressed in units of 2**-60 (tests)."""
    vals = mx.array(np.concatenate([[np.float32(xm)], np.asarray(values, np.float32)]).astype(np.float32))
    n = int(vals.shape[0]) - 1
    w = mx.array(words(temperature=temperature), mx.uint32)
    (out,) = _kernel("probe")(inputs=[vals, w, _etab(), _const([n], mx.uint32)], template=[],
                              grid=(max(n, 1), 1, 1), threadgroup=(min(max(n, 1), 256), 1, 1),
                              output_shapes=[(n, 2)], output_dtypes=[mx.float32])
    mx.eval(out)
    parts = np.asarray(out).astype(np.float64)
    return (parts[:, 0] + parts[:, 1]) * 2.0 ** 60


def kept_reference(scores, *, temperature, top_p=1.0, top_k=0, min_p=0.0, cap=0.0):
    """The product's kept set for one row (bool (V,)): ``mtplx.sampling.apply_top_p_top_k`` on the
    float64 tempered softmax of the float32 scores, then the float32 min-p floor of
    ``ClientControlledDraw.rows``."""
    from mtplx.sampling import apply_top_p_top_k, softmax

    x = np.asarray(scores, np.float32)
    if cap and cap > 0:
        x = (np.tanh(x.astype(np.float64) / cap) * cap).astype(np.float32)
    probs = softmax(x.astype(np.float64), float(temperature))
    kept = apply_top_p_top_k(probs, top_p=float(top_p), top_k=int(top_k or 0)) > 0
    if min_p and min_p > 0:
        w = words(min_p=min_p, temperature=temperature)
        floor32 = np.array([w[5]], np.uint32).view(np.float32)[0]
        kept &= (x - x.max()) >= floor32
    return kept


__all__ = ["BINS", "CAP", "STATUS_BOUNDARY", "STATUS_OK", "STATUS_OVERFLOW", "WORDS", "active", "exact_masses",
           "filtered", "kept_reference", "merge_status", "words"]
