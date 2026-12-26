# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copied rounds along a known text, for tests of what a wide check leaves behind."""

import numpy as np

from mtplx import copied_rounds, generation
from mtplx.fast_sampling import BatchedSparseDistributions


def force(patch, walk, *, rows=(9, 25, 17, 4), broken=True):
    """The answer writes ``walk``: every round that has room for it copies the next words, ``rows`` in turns.

    The check runs and is read as always, and then the odds say the walk's own words, so all of a copy
    stands, and a round that drafts writes the walk's next word. With ``broken`` every second copy has a wrong
    word in its middle: half of it stands, and the walk's word comes in its place. Returns the copied rounds as
    they come: rows, and the odds the check was read with.
    """

    rounds, turn = [], {"at": 0, "copied": ()}
    real_sample, real_read = generation._sample_from_logits, generation._batched_target_distributions

    class Forced(copied_rounds.CopiedRounds):
        def next(self, tokens, room, checks):
            super().next(tokens, room, checks)  # books the round before, as always
            widths = [*rows[len(rounds) % len(rows):], *rows[: len(rounds) % len(rows)]]
            self._rows = next((r for r in widths if r <= room), 0)
            words = list(walk[len(tokens) : len(tokens) + self._rows - 1]) if self._rows else []
            if words and broken and len(rounds) % 2:
                words[len(words) // 2] ^= 1
            self._draft = words
            turn.update(at=len(tokens), copied=words)
            return words

        def cut(self, words, sizes=()):
            turn["copied"] = super().cut(words, sizes)
            return turn["copied"]

    def primary(*args, **kwargs):
        token, distribution = real_sample(*args, **kwargs)
        return (walk[0] if not turn["at"] else token), distribution

    def read(bank, verify_logits, accept_logits, target_logits, n, config):
        odds = real_read(bank, verify_logits, accept_logits, target_logits, n, config)
        if turn["copied"]:
            rounds.append((len(turn["copied"]) + 1, odds.token_ids.copy(), odds.probs.copy()))
        written = np.asarray(walk[turn["at"] : turn["at"] + n])[:, None]
        return BatchedSparseDistributions(written, np.ones(written.shape), vocab_size=odds.vocab_size)

    patch.setattr(generation, "_sample_from_logits", primary)
    patch.setattr(generation, "_batched_target_distributions", read)
    patch.setattr(copied_rounds, "CopiedRounds", Forced)
    patch.setattr(copied_rounds, "ladder", lambda *_, **__: dict.fromkeys(sorted(rows), 1.0))
    return rounds


def once(patch, words):
    """The answer's first round copies ``words``, or what ``words`` gives for the tokens so far, whatever that costs;
    the other rounds draft."""

    class Once(copied_rounds.CopiedRounds):
        def next(self, tokens, room, checks):
            super().next(tokens, room, checks)
            copied = list((words(tokens) if callable(words) else words)[: room - 1]) if checks == 0 else []
            self._rows = len(copied) + 1 if copied else 0
            return copied

    patch.setattr(copied_rounds, "CopiedRounds", Once)


def offer(patch, words, *, first=1, every=1, times=None):
    """From its ``first`` round on, every so many rounds, an answer is offered ``words(n)``: a copy of n words that
    fills the widest round there is room for, ``times`` of them at most. Returns, as they come, how
    many words the answer had each time the lane was asked, and the room it was given."""

    asked = []

    class Offered(copied_rounds.CopiedRounds):
        def next(self, tokens, room, checks):
            super().next(tokens, room, checks)
            asked.append((len(tokens), room))
            turn, between = divmod(self.asked - first, every)
            now = turn >= 0 and not between and (times is None or turn < times)
            self._rows = max((rows for rows in self.widths if rows <= room), default=0) if now else 0
            self._draft = words(self._rows - 1) if self._rows else ()
            return self._draft

    patch.setattr(copied_rounds, "CopiedRounds", Offered)
    return asked


def scripted(patch, answer, turns, *, wrong):
    """Copied rounds by script: each of ``turns`` is (words to check, how many of them are right), and (0, 0) drafts.
    ``answer(tokens, n)`` gives the n words that really follow. Returns what of the script is left."""

    left = list(turns)

    class Scripted(copied_rounds.CopiedRounds):
        def next(self, tokens, room, checks):
            super().next(tokens, room, checks)
            self._rows, copied = 0, []
            if left and left[0][0] < room:
                words, right = left.pop(0)
                copied = answer(tokens, words)
                if right < words:
                    copied[right] = wrong(copied[right])
                self._rows = words + 1 if words else 0
            return copied

    patch.setattr(copied_rounds, "CopiedRounds", Scripted)
    return left
