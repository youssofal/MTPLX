"""One draw for every sampler setting, inside a compiled round.

Temperature, top-p, top-k, min-p, the penalties and a logit bias are numbers a round reads
(``law_row``), not constants of its program. A setting nobody used before runs the step that is
already there, and two requests with different settings share it.

The law is the product's own (``sampling.distribution_from_logits`` after
``generation.ClientControlledDraw``): the bias on the raw scores, the repetition penalty on every
word read or written, presence and frequency on the words written, the temperature; then top-p over
the whole vocabulary, top-k and min-p. Words are ordered by score, equal scores by the lower id, so
all three filters keep a beginning of that order and the shortest one counts. Temperature 0 is
top-k 1.

Three launches, whatever the settings:

1. ``scan`` reads the scores once. Every stretch of 128 words leaves its best score and its mass.
2. ``law``, one group of threads a row, finds the last word the settings keep. Only stretches whose
   best score comes near the cut are read again: 1,024 bins over 8 nats, the bin with the cut in
   1,024, and that one in 128. What is left has one score and is cut by id. Nothing is sorted, and
   no row is too flat for it.
3. ``accept``, one group of threads a stream, checks the drafts by chain rejection against any
   sparse proposal ``q`` (a copied word has ``q`` = 1) and draws the word after the last one kept:
   from ``max(p - q, 0)`` after a rejection, else from ``p``.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Mapping, Sequence

import mlx.core as mx
import numpy as np

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

#: Numbers a stream's law has: 1/temperature, top-p, how many nats below the best min-p still keeps,
#: top-k, presence, frequency, repetition, and whether the shape table is read at all.
LAW = 8
_STRETCH = 128
_THREADS = 256
#: What ``law`` writes a row: best score, cut, last word at the cut, 1 / kept mass, fault, words kept.
_ROW = 6

_HEADER = _METAL["_HEADER"]

_SCAN = _METAL["_SCAN"]

_LAW = _METAL["_LAW"]

_ACCEPT = _METAL["_ACCEPT"]


_PROPOSE = _METAL["_PROPOSE"]


@lru_cache(maxsize=None)
def _kernel(name: str):
    inputs, outputs, source = {
        "scan": (["logits", "law", "shape", "ids"], ["stats"], _SCAN),
        "law": (["logits", "stats", "law", "shape", "ids"], ["rows"], _LAW),
        "propose": (["logits", "stats", "rows", "law", "shape", "ids", "u"], ["token", "near", "chance"], _PROPOSE),
        "accept": (["logits", "stats", "rows", "law", "shape", "ids", "q_ids", "q_probs", "u_accept", "u_sample"],
                   ["decision", "sound", "odds"], _ACCEPT),
    }[name]
    return mx.fast.metal_kernel(
        name=f"mtplx_sampler_{name}", input_names=inputs, output_names=outputs, header=_HEADER, source=source)


def law_row(sampler: Any) -> list[float]:
    """``sampler`` (``SamplerConfig``, or anything with its fields) as the ``LAW`` numbers a round reads."""

    from ..sampling import PENALTY_MAX, PENALTY_MIN

    def number(name: str, neutral: float) -> float:
        value = getattr(sampler, name, None)
        return neutral if value is None else float(value)

    presence, frequency = (
        min(max(number(name, 0.0), PENALTY_MIN), PENALTY_MAX) for name in ("presence_penalty", "frequency_penalty"))
    repetition = number("repetition_penalty", 1.0) or 1.0
    shaped = float(bool(presence or frequency or repetition != 1.0 or getattr(sampler, "logit_bias", ())))
    temperature = number("temperature", 0.0)
    if temperature <= 0.0:
        return [1.0, 1.0, math.inf, 1.0, presence, frequency, repetition, shaped]
    top_p, min_p, top_k = number("top_p", 1.0), min(number("min_p", 0.0), 1.0), max(0, int(number("top_k", 0.0)))
    return [1.0 / max(temperature, 1e-6), top_p if 0.0 < top_p < 1.0 else 1.0,
            -math.log(min_p) if min_p > 0.0 else math.inf, float(top_k), presence, frequency, repetition, shaped]


def proposal_row(sampler: Any, support: int) -> list[float]:
    """The law a draft is drawn by: the sampler's own, without penalties and with at most ``support`` words.

    Any proposal keeps the answer's law. One shaped like it is accepted more often."""

    row = law_row(sampler)
    row[3] = min(row[3] or support, support)
    return [*row[:4], 0.0, 0.0, 1.0, 0.0]


def laws(samplers: Sequence[Any]) -> mx.array:
    """``[streams, LAW]`` for a round's streams."""

    return mx.array(np.asarray([law_row(s) for s in samplers], dtype=np.float32))


def _on_gpu() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu


def _read(logits: mx.array, law: mx.array, shape: mx.array, ids: mx.array) -> tuple[mx.array, mx.array, list]:
    """The first two launches over the rows of ``ids [streams, width]``, and the sizes the third one shares."""

    rows, vocab, width = int(logits.shape[0]), int(logits.shape[1]), int(ids.shape[1])
    stretches = -(-vocab // _STRETCH)
    groups = _THREADS // 32
    size = [("VOCAB", vocab), ("STRETCHES", stretches), ("WIDTH", width), ("LAW", LAW)]
    team = [*size, ("THREADS", _THREADS), ("GROUPS", groups), ("ROW", _ROW), ("BINS", 1024)]
    (stats,) = _kernel("scan")(
        inputs=[logits, law, shape, ids], template=size,
        grid=(-(-stretches // groups) * _THREADS, rows, 1), threadgroup=(_THREADS, 1, 1),
        output_shapes=[(rows, stretches, 2)], output_dtypes=[mx.float32])
    (found,) = _kernel("law")(
        inputs=[logits, stats, law, shape, ids], template=team,
        grid=(rows * _THREADS, 1, 1), threadgroup=(_THREADS, 1, 1),
        output_shapes=[(rows, _ROW)], output_dtypes=[mx.uint32])
    return stats, found, team


def propose(
    logits: mx.array, law: mx.array, u: mx.array, support: int
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Draw one draft a row, lazily: ``(word [rows], near [rows, support], chance [rows, support], sound [rows])``.

    ``law [rows, LAW]`` are ``proposal_row``s for this ``support``. ``near`` and ``chance`` say what the word was
    drawn from, -1 and 0 where fewer words were kept: what ``accept`` takes as ``q_ids`` and ``q_probs``. ``sound``
    is false for a row without finite scores: word 0 is proposed there as a certain one.
    """

    rows, vocab, support = int(logits.shape[0]), int(logits.shape[1]), int(support)
    ids, u = mx.zeros((rows, 1), mx.int32), u.reshape(rows).astype(mx.float32)
    if not _on_gpu():
        p = probabilities(logits, ids, law, None)
        column = mx.arange(vocab, dtype=mx.int32)[None, :]
        near = mx.sort(mx.where(p > 0, column, vocab), axis=-1)[:, :support]
        if near.shape[1] < support:
            near = mx.pad(near, [(0, 0), (0, support - near.shape[1])], constant_values=vocab)
        chance = mx.where(near < vocab, mx.take_along_axis(p, mx.minimum(near, vocab - 1), axis=-1), 0.0)
        near = mx.where(near < vocab, near, -1)
        run = mx.cumsum(chance, axis=-1)
        last = mx.maximum(mx.sum(chance > 0, axis=-1) - 1, 0)
        at = mx.minimum(mx.sum(run <= u[:, None] * run[:, -1:], axis=-1), last)[:, None]
        sound = _finite(logits)
        near = mx.where(sound[:, None], near, mx.minimum(mx.arange(support, dtype=mx.int32), 1) * -1)
        chance = mx.where(sound[:, None], chance, (near == 0).astype(mx.float32))
        return mx.where(sound, mx.take_along_axis(near, at, axis=-1)[:, 0], 0), near, chance, sound
    blank = mx.zeros((1,), mx.float32)
    stats, found, team = _read(logits, law, blank, ids)
    word, near, chance = _kernel("propose")(
        inputs=[logits, stats, found, law, blank, ids, u], template=[*team, ("SUPPORT", support)],
        grid=(rows * _THREADS, 1, 1), threadgroup=(_THREADS, 1, 1),
        output_shapes=[(rows,), (rows, support), (rows, support)], output_dtypes=[mx.int32, mx.int32, mx.float32])
    return word, near, chance, found[:, 4] == 0


def _finite(logits: mx.array) -> mx.array:
    """Which rows have a best score and no NaN. Forbidden words (-inf) are no fault."""

    return mx.isfinite(mx.max(logits.astype(mx.float32), axis=-1)) & ~mx.any(mx.isnan(logits), axis=-1)


def accept(
    logits: mx.array, ids: mx.array, q_ids: mx.array | None, q_probs: mx.array | None,
    law: mx.array, shape: mx.array | None, u_accept: mx.array | None, u_sample: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """Check each stream's drafts and draw the word that follows, lazily.

    ``logits [streams * width, vocab]`` are the check's rows, ``ids [streams, width]`` the word each
    stream ends on and its drafts, ``q_ids`` and ``q_probs [streams, width - 1, support]`` what the
    drafts were drawn from. ``law [streams, LAW]``; ``shape [streams, 2, vocab]`` says how often each
    word was written plus one (1: only read, 0: neither) and its bias, and is read only where the law
    says so (None: no law here does). ``u_accept [streams, width - 1]`` and ``u_sample [streams, n]``
    lie in [0, 1). A width of 1 is a plain draw. Returns ``(decision [2, streams], sound [streams],
    odds [streams, width - 1])``: how many drafts stand and the word that follows them, 0 where a row
    held no finite scores, and the chance each draft had, 0 behind the first that fell.
    """

    streams, width = int(ids.shape[0]), int(ids.shape[1])
    if int(logits.shape[0]) != streams * width:
        raise ValueError(f"{logits.shape[0]} rows of scores for {streams} streams of {width}")
    ids = ids.astype(mx.int32)
    if width == 1:
        q_ids, q_probs = mx.zeros((streams, 1, 1), mx.int32), mx.zeros((streams, 1, 1), mx.float32)
        u_accept = mx.zeros((streams, 1), mx.float32)
    support, finals = int(q_ids.shape[2]), int(u_sample.shape[1])
    q_ids, q_probs = q_ids.astype(mx.int32), q_probs.astype(mx.float32)
    if not _on_gpu() or support > 8 * _STRETCH:  # the third launch holds every word against every proposed one
        return _accept_plain(logits, ids, q_ids, q_probs, law, shape, u_accept, u_sample)
    shape = mx.zeros((1,), mx.float32) if shape is None else shape
    stats, found, team = _read(logits, law, shape, ids)
    return tuple(_kernel("accept")(
        inputs=[logits, stats, found, law, shape, ids, q_ids, q_probs, u_accept.astype(mx.float32),
                u_sample.astype(mx.float32)],
        template=[*team, ("SUPPORT", support), ("FINALS", finals)],
        grid=(streams * _THREADS, 1, 1), threadgroup=(_THREADS, 1, 1),
        output_shapes=[(2, streams), (streams,), (streams, max(width, 2) - 1)],
        output_dtypes=[mx.int32, mx.int32, mx.float32]))


def draw_word(
    row: mx.array, law: mx.array, shape: mx.array | None, coin: float, overlay: Mapping[int, float] | None = None
) -> int:
    """The word one row of scores gives, at once. ``overlay`` is taken off the scores first."""

    row = row.reshape(1, -1)
    if overlay:
        words = mx.array([int(word) for word in overlay], dtype=mx.int32)
        row = row.astype(mx.float32).at[0, words].add(-mx.array([float(less) for less in overlay.values()]))
    decision, sound, _ = accept(
        row, mx.zeros((1, 1), mx.int32), None, None, law, shape, None, mx.array([[coin]], dtype=mx.float32))
    mx.eval(decision, sound)
    if not int(sound.item()):
        from ..sampling import non_finite_logits_error

        raise non_finite_logits_error(np.asarray(row.astype(mx.float32)), "sampler_law.draw_word")
    return int(decision[1, 0].item())


def probabilities(logits: mx.array, ids: mx.array, law: mx.array, shape: mx.array | None) -> mx.array:
    """``[rows, vocab]``, every row's law in full: the plain statements ``accept`` is checked against."""

    streams, width = int(ids.shape[0]), int(ids.shape[1])
    vocab = int(logits.shape[1])
    who = mx.repeat(mx.arange(streams), width)
    inverse, top_p, floor, top_k, presence, frequency, repetition, shaped = (law[who, i, None] for i in range(LAW))
    x = logits.astype(mx.float32)
    if shape is not None:
        column = mx.arange(vocab, dtype=mx.int32)[None, None, :]
        new = mx.zeros((streams, 1, vocab))
        if width > 1:
            new = mx.concatenate([new, mx.cumsum((ids[:, 1:, None] == column).astype(mx.float32), axis=1)], axis=1)
        new = new.reshape(streams * width, vocab)
        told, bias = shape[who, 0], shape[who, 1]
        seen = mx.where(new > 0, mx.maximum(told, 1.0) + new, told)
        written = mx.maximum(seen - 1.0, 0.0)
        y = x + bias
        y = mx.where(seen > 0, mx.where(y > 0, y / repetition, y * repetition), y)
        y = mx.where(written > 0, y - (frequency * written + presence), y)
        x = mx.where(shaped != 0, y, x)
    nats = (mx.max(x, axis=-1, keepdims=True) - x) * inverse
    order = mx.argsort(nats, axis=-1)
    p = mx.softmax(-nats, axis=-1)
    ranked = mx.take_along_axis(p, order, axis=-1)
    rank = mx.arange(vocab)[None, :]
    before = mx.cumsum(ranked, axis=-1) - ranked
    keep = ((top_p >= 1.0) | (before < top_p) | (rank == 0)) & ((top_k <= 0) | (rank < top_k))
    keep = keep & (mx.take_along_axis(nats, order, axis=-1) <= floor)
    kept = mx.put_along_axis(mx.zeros_like(p), order, mx.where(keep, ranked, 0.0), axis=-1)
    return kept / mx.sum(kept, axis=-1, keepdims=True)


def _accept_plain(logits, ids, q_ids, q_probs, law, shape, u_accept, u_sample):
    """``accept`` in ordinary operations, for a Mac's processor and for the tests."""

    streams, width = ids.shape
    vocab = int(logits.shape[1])
    p = probabilities(logits, ids, law, shape).reshape(streams, width, vocab)
    kept, odds = mx.zeros((streams,), mx.int32), mx.zeros((streams, max(width, 2) - 1), mx.float32)
    line = mx.arange(streams)
    if width > 1:
        words = ids[:, 1:]
        mine = mx.take_along_axis(p[:, :-1], words[..., None], axis=-1)[..., 0]
        theirs = mx.sum(mx.where(q_ids == words[..., None], q_probs, 0.0), axis=-1)
        chance = mx.where(theirs > 0, mx.minimum(1.0, mine / mx.maximum(theirs, 1e-30)), (mine > 0).astype(mx.float32))
        stand = mx.cumprod((u_accept < chance).astype(mx.int32), axis=1)
        kept = mx.sum(stand, axis=1).astype(mx.int32)
        odds = mx.where(mx.concatenate([mx.ones((streams, 1), mx.int32), stand[:, :-1]], axis=1) > 0, chance, 0.0)
    left = p[line, kept]
    if width > 1:
        at = mx.minimum(kept, width - 2)
        proposed = mx.zeros((streams, vocab)).at[line[:, None], q_ids[line, at]].add(q_probs[line, at])
        rest = mx.maximum(left - proposed, 0.0)
        rest = mx.where(mx.sum(rest, axis=-1, keepdims=True) > 0, rest, left)
        left = mx.where((kept < width - 1)[:, None], rest, left)
    through = mx.cumsum(left, axis=-1)
    u = u_sample[line, mx.minimum(kept, u_sample.shape[1] - 1)][:, None]
    hit = (left > 0) & (through > u * through[:, -1:])
    column = mx.arange(vocab, dtype=mx.int32)[None, :]
    first = mx.min(mx.where(hit, column, vocab), axis=-1)
    word = mx.where(first < vocab, first, mx.max(mx.where(left > 0, column, 0), axis=-1))
    sound = mx.all(_finite(logits).reshape(streams, width), axis=-1)
    return mx.stack([kept, word.astype(mx.int32)]), sound.astype(mx.int32), odds


class Shape:
    """A stream's shape table: how often each word was read or written, and its bias.

    ``told(committed)`` counts the words written since the last call, in place: call it when no round
    that reads the table is under way. A stream without penalties or bias shares one table of zeros,
    which no round reads.
    """

    _blank: dict[int, mx.array] = {}

    def __init__(self, sampler: Any, prompt: Sequence[int], vocab: int) -> None:
        self.vocab, self.done = int(vocab), 0
        self.shaped = bool(law_row(sampler)[7])
        if not self.shaped:
            if self.vocab not in self._blank:
                self._blank[self.vocab] = mx.zeros((1, 2, self.vocab), mx.float32)
                mx.eval(self._blank[self.vocab])
            self.table = self._blank[self.vocab]
            return
        table = np.zeros((1, 2, self.vocab), dtype=np.float32)
        if float(getattr(sampler, "repetition_penalty", 1.0) or 1.0) != 1.0:
            read = np.asarray(prompt, dtype=np.int64)
            table[0, 0, read[(read >= 0) & (read < self.vocab)]] = 1.0
        for word, bias in getattr(sampler, "logit_bias", ()) or ():
            if 0 <= int(word) < self.vocab:
                table[0, 1, int(word)] = float(bias)
        self.table = mx.array(table)
        mx.eval(self.table)
        self._seen = np.array(self.table, copy=False)[0, 0]  # the table's own memory

    def told(self, committed: Sequence[int]) -> mx.array:
        if self.shaped:
            for word in committed[self.done:]:
                if 0 <= int(word) < self.vocab:
                    self._seen[int(word)] = max(self._seen[int(word)], 1.0) + 1.0
            self.done = len(committed)
        return self.table


__all__ = ["LAW", "Shape", "accept", "draw_word", "law_row", "laws", "probabilities", "proposal_row", "propose"]
