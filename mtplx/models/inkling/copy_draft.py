"""Copied text in Inkling's rounds.

``mtplx.copied_rounds`` finds the passage and says when a round of copied words alone pays. The draft
head rests then. A passage that does not carry a round, or that belongs to an answer sharing its round
with others, can still be one more branch of the tree the drafter has checked (``beside``).
"""

from __future__ import annotations

from collections import Counter

from mtplx import copied_rounds, copied_text


class PromptCopy:
    """One answer's copied words, and how the app and the log count them."""

    def __init__(self, prompt_ids, *, rungs, rt=None, image_pad=None, steady=False):
        """``rungs``: rows a round of copies alone may have and their first costs (``copied_rounds.ladder``).
        ``steady``: the same words always get the same rounds (a chosen seed, temperature 0)."""

        self.image_pad, self._own_s = image_pad, 0.0
        self._rounds = copied_rounds.rounds(
            rt, prompt_ids, rungs, clock=None if steady else lambda: self._own_s) if rungs and copied_text.enabled() else None
        self.disabled_reason = (
            "disabled_by_setting" if not copied_text.enabled() else "no_verified_proposal_rows" if not rungs
            else "native_lane_unavailable" if self._rounds is None else None
        )
        self.verify_calls = self.rounds = self.drafted = self.accepted = self.accepted_blocks = 0
        self.copy_round_s = self.ordinary_round_s = 0.0
        self.declines, self.verify_rows = Counter(), Counter()
        self._way, self._ways = None, {}

    def _fits(self, words, constraint):
        """``words`` up to the first one that cannot stand here: a picture's place, or what the grammar forbids."""

        words = [int(word) for word in words]
        if self.image_pad in words:
            words = words[: words.index(self.image_pad)]
            self.declines["image_embedding_position"] += 1
        if words and constraint is not None:
            legal = constraint.validate_prefix(words)
            if legal < len(words):
                words = words[:legal]
                self.declines["grammar"] += 1
        return words

    def propose(self, tokens, remaining, constraint=None):
        """Once a round: the copied words that are this round's whole check, or None to draft as usual."""

        self._way = None
        if self._rounds is None:
            self.declines[self.disabled_reason] += 1
            return None
        words = self._rounds.next(tokens, remaining, self.verify_calls)
        if (fits := len(self._fits(words, constraint))) < len(words):
            words = self._rounds.cut(fits)
        if not words:
            self.declines["no_round_of_its_own"] += 1
            return None
        self._way = "alone"
        return [int(word) for word in words]

    def beside(self, words, constraint=None):
        """After ``propose`` gave None: up to ``words`` copied words for a branch of the tree, or None."""

        found = self._fits(self._rounds.beside(words), constraint) if self._rounds is not None and words > 0 else None
        self._way = "beside" if found else None
        return found or None

    def shared(self, tokens, remaining, constraint=None):
        """``beside`` for a round that several answers share, where no answer's copies set the width."""

        self._way = None
        if self._rounds is None:
            return None
        self._rounds.next(tokens, 0, self.verify_calls)
        return self.beside(min(remaining, copied_rounds.TREE_WORDS), constraint)

    @property
    def tree_sources(self):
        return {way: dict(counts) for way, counts in self._ways.items()}

    def observe_tree(self, credit, width, emitted_tokens, wall_s, *, streamed, native=True):
        """A round of the tree check. ``credit``: which of the copied words stood (``DraftTree.copy_credit``)."""

        if credit is None:
            return self.observe(0, 0, emitted_tokens, wall_s, native=native)
        counts = self._ways.setdefault(self._way, Counter())
        counts.update(matches=1, matched_tokens=credit.matched, agreed_neural=credit.agreed, verified=credit.verified,
                      committed=credit.committed, streamed=credit.committed if streamed else 0)
        self.observe(credit.verified, credit.committed, emitted_tokens, wall_s, verify_width=width, native=native)

    def observe(self, offered, landed, emitted_tokens, wall_s, *, verify_width=None, native=True):
        """The round is over. ``wall_s`` is its own time: other answers' turns are not in it."""

        self.verify_calls += 1
        self._own_s += wall_s
        if self._rounds is not None and not native:
            self._rounds.untimed()
        if not offered:
            self.ordinary_round_s += wall_s
            return
        self.copy_round_s += wall_s
        self.rounds += 1
        self.verify_rows[verify_width or offered + 1] += 1
        self.drafted += offered
        self.accepted += landed
        self.accepted_blocks += int(landed > 0)

    def index(self):
        """The index of the chat's words, for the saved chat to take over."""

        return self._rounds.index() if self._rounds is not None else None

    def finish(self, tokens):
        if self._rounds is not None:
            self._rounds.finish(tokens, self.verify_calls)
        # Of the lane's figures all but those that also count the words beside a tree.
        return dict(self._rounds.figures() if self._rounds is not None else {"context_copy_probes": 0}) | dict(
            context_copy_active=self.disabled_reason is None,
            context_copy_disabled_reason=self.disabled_reason,
            context_copy_rounds=self.rounds,
            context_copy_drafted_tokens=self.drafted,
            context_copy_accepted_tokens=self.accepted,
            context_copy_accepted_blocks=self.accepted_blocks,
            context_copy_declines=dict(self.declines),
            context_copy_verify_rows={str(width): count for width, count in sorted(self.verify_rows.items())},
            context_copy_timing_s={"copy_rounds": self.copy_round_s, "ordinary_rounds": self.ordinary_round_s},
        )
