"""Which recurrent checkpoints a conversation keeps, and why.

A checkpoint (a "boundary record" ``(position, recurrent snapshot, hidden)``)
is the recurrent state (GDN matrix state, conv and PLE tails) after the first
``position`` tokens of a prompt, captured during prefill. A hybrid model can
only resume at a checkpoint at or below the matched prefix: the KV is trimmed
to it and the rest of the prompt is prefilled again. Each one costs about
115.6 MB on Flash-Next, so a conversation keeps a few.

Prefill captures one at every chunk edge (and at the tail ladder's rungs).
Until 2026-09-30 the list was thinned back to eight after every capture,
keeping one record per power-of-two distance from the NEWEST record. Thinning
again each time the newest record moved eroded the middle: on 2026-09-29 a
16,371-token match restored at 4,096 (B-cache 2.6 reproduced it with the real
function). The kept set is now chosen from anchors that do not move as the
frontier advances, in this order:

* the prompt-end anchor: the checkpoint where the conversation's next prompt
  leaves this one (``next_prompt_leaves_at``, or the end of the part the
  client marked as the one it sends again); without one there, the newest
  checkpoint at least ``tail_backoff`` tokens before the prompt end;
* for an image prompt, the pre-image anchor: the newest checkpoint at or
  before its first image, where a turn that changes that image resumes;
* the turn-start anchor: the newest checkpoint at or before the first token
  of the answer to the last real user message (``user_turn_start``), where
  the next user turn's history changes when the chat template drops this
  turn's thinking (Qwen 3.5 and 3.6), kept through the turn's whole tool loop;
* the restore point this prefill resumed from (the previous prompt's end);
* the end of the prompt's system segment (``system_segment_end``), where a
  new session of the same client resumes;
* the newest checkpoint;
* where other conversations with the same beginning left it
  (``SessionBank.learn_parting_place``): the next one leaves there too;
* a fixed absolute grid: the first checkpoint in every ``grid_tokens`` cell,
  thinned by halving its resolution when the budget cannot hold every cell
  (every 16,384 tokens, then 32,768, ...), so a kept grid anchor keeps its
  position and a restore point once covered stays covered at the resolution
  the budget affords;
* then the newest remaining checkpoints while the budget lasts.

A checkpoint's grid rank depends only on its cell and the cell of the
checkpoint before it, and dropping a checkpoint that shares its cell with an
earlier one never changes a later one's rank. So within one prefill,
trimming after every capture keeps exactly what trimming once at the end
would, and the order captures arrive in cannot erode the set (tested on
random prefills). Across turns a dropped checkpoint stays dropped: a session
that grew long and then rewound keeps the grid its longest prompt could
afford, never less.

Retention is bounded by bytes, passed in by the caller (``budget_bytes``, the
session bank's ``checkpoint_budget_bytes``). Without one it is what today's
memory plan prices: ``MTPLX_GDN_BOUNDARY_MAX`` (8) checkpoints of the model at
hand. A restore never starts past the proven matched prefix: selection
(``SessionBankEntry.recurrent_boundary_at_or_below``) only ever returns a
checkpoint at or below it, and ``image_spans`` keeps every checkpoint of an
image prompt out of its images (a restore never resumes with part of an
image's rows, ``vision.splice.inside_image``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any, Iterable, Sequence

from .token_ids import token_numbers

#: Cell width of the absolute grid, in tokens.
GRID_TOKENS = 8192
#: A system segment shorter than this gets no checkpoint of its own.
SYSTEM_SEGMENT_MIN_TOKENS = 2048
#: What a checkpoint for other sessions, inside the system segment, has to save.
PARTING_MIN_TOKENS = 512
#: Checkpoints kept when the caller gives no byte budget (the count the
#: prefill memory plan has always priced: eight boundary snapshots).
DEFAULT_CHECKPOINT_COUNT = 8
#: Where the prompt-end anchor sits, in tokens before the prompt end
#: (MTPLX_GDN_BOUNDARY_TAIL_BACKOFF's default, where the tail ladder puts it).
DEFAULT_TAIL_BACKOFF = 64

#: Two checkpoints this few tokens apart stand in for each other: whoever needs the later one reads that much more.
NEIGHBOUR_TOKENS = 512

_FIRST_LEVEL = 1 << 30  # the first checkpoint represents every grid cell


def default_checkpoint_count() -> int:
    """``MTPLX_GDN_BOUNDARY_MAX``: the no-budget retention, in checkpoints."""

    raw = os.environ.get("MTPLX_GDN_BOUNDARY_MAX", str(DEFAULT_CHECKPOINT_COUNT))
    try:
        return max(2, int(raw))
    except (TypeError, ValueError):
        return DEFAULT_CHECKPOINT_COUNT


def default_tail_backoff() -> int:
    """``MTPLX_GDN_BOUNDARY_TAIL_BACKOFF``: how far before the prompt end the
    prefill's tail ladder puts its top rung, the prompt-end anchor. The one
    parse of it, so the prefill and the session bank agree on the anchor."""

    raw = os.environ.get("MTPLX_GDN_BOUNDARY_TAIL_BACKOFF", str(DEFAULT_TAIL_BACKOFF))
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return DEFAULT_TAIL_BACKOFF


def system_prompt_checkpoint_enabled() -> bool:
    """``MTPLX_SYSTEM_PROMPT_CHECKPOINT=0`` turns off the checkpoint at the
    end of a system prompt and the SSD lane's exact point that serves it."""

    raw = str(os.environ.get("MTPLX_SYSTEM_PROMPT_CHECKPOINT", "1")).strip().lower()
    return raw not in {"0", "false", "off", "no"}


#: ``(<|im_start|> id, ids of "system")`` of the served model's chat template,
#: registered once by the runtime that owns the tokenizer so consecutive
#: leading system turns (e.g. Qwen 4's effort/tools header followed by the
#: caller's system/developer prompt) collapse into one preamble anchor.
_SYSTEM_MARKERS: tuple[int, tuple[int, ...]] | None = None


def configure_system_markers(
    markers: tuple[int, tuple[int, ...]] | None,
) -> None:
    global _SYSTEM_MARKERS
    _SYSTEM_MARKERS = markers


def system_segment_end(
    tokens: Sequence[int],
    *,
    system_role: Sequence[int] | None = None,
) -> int | None:
    """Where a chat prompt's leading system preamble ends, in tokens: the next
    occurrence of the token the prompt opens with (ChatML's ``<|im_start|>``)
    that is NOT another consecutive system turn, when the combined preamble is
    at least ``SYSTEM_SEGMENT_MIN_TOKENS`` long.

    For an agent client the leading system block(s) hold its reasoning/tools
    header and system prompt (one turn on Qwen 3.5/3.6; two consecutive
    ``<|im_start|>system`` turns on Qwen 4), which every new session, subagent,
    and compacted conversation sends again token for token before a different
    first user message. Prefill records a checkpoint here for such prompts and
    every retention keeps it; a template that opens with a BOS token has none.
    ``MTPLX_SYSTEM_PROMPT_CHECKPOINT=0`` turns the checkpoint off.
    """

    if not system_prompt_checkpoint_enabled() or len(tokens) < 2:
        return None
    if not hasattr(tokens, "index"):
        tokens = tuple(tokens)
    start_tok = tokens[0]
    try:
        # A C-level scan that stops at the first turn's end, a few hundred to a
        # few thousand tokens in for an agent prompt.
        end = int(tokens.index(start_tok, 1))
    except ValueError:
        return None
    role: tuple[int, ...] | None = None
    if system_role:
        role = tuple(int(t) for t in system_role)
    elif _SYSTEM_MARKERS is not None and int(start_tok) == int(_SYSTEM_MARKERS[0]):
        role = _SYSTEM_MARKERS[1]
    if role:
        rlen = len(role)
        n = len(tokens)
        if 1 + rlen <= n and tuple(int(t) for t in tokens[1 : 1 + rlen]) == role:
            while (
                end + 1 + rlen <= n
                and tuple(int(t) for t in tokens[end + 1 : end + 1 + rlen]) == role
            ):
                try:
                    end = int(tokens.index(start_tok, end + 1))
                except ValueError:
                    return None
    return end if end >= SYSTEM_SEGMENT_MIN_TOKENS else None


#: ``(<|im_start|> id, ids of "user\n", ids of "assistant\n", <tool_response> id)``
#: of the served model's chat template, registered once by the runtime that
#: owns the tokenizer (``configure_turn_markers``); None leaves the turn-start
#: anchor off (the session bank itself has no tokenizer).
_TURN_MARKERS: tuple[int, tuple[int, ...], tuple[int, ...], int] | None = None


def configure_turn_markers(
    markers: tuple[int, tuple[int, ...], tuple[int, ...], int] | None,
) -> None:
    global _TURN_MARKERS
    _TURN_MARKERS = markers


def turn_markers() -> tuple[int, tuple[int, ...], tuple[int, ...], int] | None:
    return _TURN_MARKERS


def reply_end_checkpoint_enabled() -> bool:
    """``MTPLX_REPLY_BOUNDARY_FOLD=0`` disables assistant reply-end anchoring."""
    raw = str(os.environ.get("MTPLX_REPLY_BOUNDARY_FOLD", "1")).strip().lower()
    return raw not in {"0", "false", "off", "no"}


#: Token IDs that close a ChatML turn (typically ``(<|im_end|> id,)``),
#: registered once by the runtime owning the tokenizer so multi-turn sessions
#: can pin exact assistant reply-end boundaries without carrying a tokenizer.
_REPLY_END_MARKERS: tuple[int, ...] | None = None


def configure_reply_end_markers(
    markers: int | Sequence[int] | None,
) -> None:
    global _REPLY_END_MARKERS
    if markers is None:
        _REPLY_END_MARKERS = None
    elif isinstance(markers, int):
        _REPLY_END_MARKERS = (int(markers),)
    else:
        parsed = tuple(sorted({int(t) for t in markers if int(t) >= 0}))
        _REPLY_END_MARKERS = parsed or None


def reply_end_markers() -> tuple[int, ...] | None:
    return _REPLY_END_MARKERS


def _resolve_end_ids(
    end_token_ids: int | Sequence[int] | None,
) -> tuple[int, ...] | None:
    if end_token_ids is not None:
        if isinstance(end_token_ids, int):
            return (int(end_token_ids),) if end_token_ids >= 0 else None
        parsed = tuple(sorted({int(t) for t in end_token_ids if int(t) >= 0}))
        return parsed or None
    return _REPLY_END_MARKERS


def assistant_reply_end_positions(
    tokens: Sequence[int] | None,
    *,
    limit: int | None = None,
    min_position: int = 0,
    end_token_ids: int | Sequence[int] | None = None,
    turn_marker_override: tuple[int, tuple[int, ...], tuple[int, ...], int] | None = None,
) -> tuple[int, ...]:
    """Return ascending 1-based boundary positions right after assistant ``<|im_end|>``.

    Position ``p`` means ``tokens[p - 1]`` is a closing ``<|im_end|>`` token,
    so ``tokens[:p]`` spans the exact completed assistant reply (including its
    closing stop token). When ChatML turn markers are configured (or provided
    via ``turn_marker_override``), only ``<|im_end|>`` tokens closing an
    ``<|im_start|>assistant`` turn are emitted. Without turn markers, matches
    closing tokens strictly after ``min_position`` (e.g. ``len(prompt_ids)``).
    """
    if not reply_end_checkpoint_enabled() or not tokens:
        return ()
    resolved_ends = _resolve_end_ids(end_token_ids)
    if not resolved_ends:
        return ()
    end = len(tokens) if limit is None else max(0, min(len(tokens), int(limit)))
    floor = max(0, int(min_position))
    if end <= floor:
        return ()
    end_set = frozenset(resolved_ends)
    markers = turn_marker_override if turn_marker_override is not None else _TURN_MARKERS
    positions: list[int] = []
    if markers is not None:
        start_id, _user_ids, assistant_ids, _tool_id = markers
        alen = len(assistant_ids)
        in_assistant = False
        i = 0
        while i < end:
            tok = int(tokens[i])
            if tok == int(start_id):
                role_end = i + 1 + alen
                if role_end <= end and tuple(
                    int(tokens[j]) for j in range(i + 1, role_end)
                ) == tuple(int(t) for t in assistant_ids):
                    in_assistant = True
                    i = role_end
                    continue
                in_assistant = False
            elif in_assistant and tok in end_set:
                pos = i + 1
                if pos > floor:
                    positions.append(pos)
                in_assistant = False
            i += 1
        return tuple(positions)
    for i in range(floor, end):
        if int(tokens[i]) in end_set:
            positions.append(i + 1)
    return tuple(positions)


def last_assistant_reply_end(
    tokens: Sequence[int] | None,
    *,
    limit: int | None = None,
    min_position: int = 0,
    end_token_ids: int | Sequence[int] | None = None,
    turn_marker_override: tuple[int, tuple[int, ...], tuple[int, ...], int] | None = None,
) -> int | None:
    """Return the newest assistant reply-end position (``<|im_end|>`` + 1), or None."""
    positions = assistant_reply_end_positions(
        tokens,
        limit=limit,
        min_position=min_position,
        end_token_ids=end_token_ids,
        turn_marker_override=turn_marker_override,
    )
    return positions[-1] if positions else None


def user_turn_start(tokens: Sequence[int] | None, *, limit: int | None = None) -> int | None:
    """The position of the first token of the answer to the last real user
    message in ``tokens[:limit]`` (a ChatML user turn that is not a tool
    result), or None.

    With thinking on, the Qwen 3.5 and 3.6 templates drop the thinking of
    every assistant message before the last user message, so when the next
    user message arrives the history changes right here: everything the turn
    wrote after it (its tool calls, the tool results, its answer) is read
    again. A checkpoint at or before this position is what that read resumes
    from (17 Nov 2026, founder's Pi task on the 35B: the turn's checkpoint at
    22,164 was evicted by tool-result checkpoints and the next turn resumed at
    18,176, 4,051 tokens earlier).
    """

    markers = _TURN_MARKERS
    if markers is None or not tokens:
        return None
    start_id, user_ids, assistant_ids, tool_id = markers
    import numpy as np

    end = len(tokens) if limit is None else max(0, min(len(tokens), int(limit)))
    if end <= 0:
        return None
    ids = token_numbers(tokens)[:end]
    starts = np.flatnonzero(ids == start_id)
    # The turns with a user's role and a first token after it, all at once: an
    # agent's tool loop is hundreds of them long.
    turns = starts[starts + 1 + len(user_ids) < end]
    for offset, token in enumerate(user_ids, 1):
        turns = turns[ids[turns + offset] == token]
    turns = turns[ids[turns + 1 + len(user_ids)] != tool_id]
    if not len(turns):
        return None
    after = int(np.searchsorted(starts, turns[-1])) + 1
    if after >= len(starts):
        return None
    answer = int(starts[after])
    answer_end = answer + 1 + len(assistant_ids)
    if answer_end > end or ids[answer + 1 : answer_end].tolist() != list(assistant_ids):
        return None
    return answer_end


def next_prompt_leaves_at(tokens: Sequence[int] | None) -> int | None:
    """Where a chat prompt and the next one of its conversation part: right
    after the last ``<|im_start|>``, the one that opens the answer. A request
    that adds a message of its own to the prompt writes another role there
    (a client's side question, GitHub #808), and a history that writes the
    opening of the answer differently leaves a token or two later. The same
    position with the answer appended. None without ChatML markers."""

    markers = _TURN_MARKERS
    if markers is None or not tokens:
        return None
    import numpy as np

    opens = np.flatnonzero(token_numbers(tokens) == markers[0])
    return int(opens[-1]) + 1 if len(opens) else None


def last_prompt_left_at(tokens: Sequence[int] | None) -> int | None:
    """``next_prompt_leaves_at`` of the prompt before this one: right after the ``<|im_start|>`` that opened its answer."""

    markers = _TURN_MARKERS
    if markers is None or not tokens:
        return None
    import numpy as np

    start_id, _user_ids, assistant_ids, _tool_id = markers
    ids = token_numbers(tokens)
    for start in np.flatnonzero(ids == start_id)[-2::-1]:
        if ids[start + 1 : start + 1 + len(assistant_ids)].tolist() == list(assistant_ids):
            return int(start) + 1
    return None


def first_answer_start(tokens: Sequence[int]) -> int | None:
    """Where a chat prompt's first answer begins. Before it stand the system prompt, the tools and the first message: what
    different conversations can have in common. None without ChatML markers."""

    markers = _TURN_MARKERS
    if markers is None:
        return None
    import numpy as np

    start_id, _user_ids, assistant_ids, _tool_id = markers
    ids = token_numbers(tokens)
    for start in np.flatnonzero(ids == start_id):
        if ids[start + 1 : start + 1 + len(assistant_ids)].tolist() == list(assistant_ids):
            return int(start)
    return None


@dataclass(frozen=True)
class AnchorPlan:
    """What one prefill knows about its checkpoints before capturing any.

    ``prompt_end``: the last position this prefill can checkpoint (the prompt
    length minus one; None when unknown, and the newest checkpoint stands in).
    ``restore_point``: where the prefill resumed from a stored entry.
    ``stable_prefix``: where the conversation's next prompt leaves this one,
    when known. A checkpoint there is the prompt-end anchor; without one the
    anchor is the newest ``tail_backoff`` tokens before the end.
    ``ceiling``: no checkpoint past this position.
    ``image_spans``: ``[start, end)`` of each image's rows in an image prompt;
    no checkpoint strictly inside one. Image prompts kept none past their
    first image until the restores could resume past a whole image (the
    content-keyed near-prefix lane, 2026-09-30); a checkpoint between or
    after images is a state a cold prefill of the same keyed prefix reaches
    exactly.
    ``system_end``: the end of the prompt's system segment
    (``system_segment_end``), protected: the checkpoint there shares the
    grid's first cell with the chunk-grid checkpoint below it, which the
    grid keeps first, so it was the first one dropped.
    ``turn_start``: ``user_turn_start`` of the prompt, protected: the newest
    checkpoint at or before it is where the next user turn resumes.
    ``parting``: ``SessionBank.learn_parting_place`` of the prompt, protected.
    Without one near the end of the system segment, ``front_anchor`` is.
    """

    budget_bytes: int | None = None
    record_count: int | None = None
    prompt_end: int | None = None
    tail_backoff: int = DEFAULT_TAIL_BACKOFF
    restore_point: int | None = None
    stable_prefix: int | None = None
    ceiling: int | None = None
    image_spans: tuple[tuple[int, int], ...] = ()
    grid_tokens: int = GRID_TOKENS
    system_end: int | None = None
    turn_start: int | None = None
    reply_end: int | None = None
    parting: tuple[int, ...] = ()

    def admits(self, position: int) -> bool:
        position = int(position)
        if self.ceiling is not None and position > int(self.ceiling):
            return False
        return not any(
            int(start) < position < int(end) for start, end in self.image_spans
        )

    def prompt_end_anchor(self, positions: Sequence[int]) -> int | None:
        """Of the ascending checkpoint ``positions``, the one the
        conversation's next prompt resumes at."""

        if self.stable_prefix is not None and int(self.stable_prefix) in positions:
            return int(self.stable_prefix)
        end = positions[-1] if self.prompt_end is None else int(self.prompt_end)
        limit = end - max(0, int(self.tail_backoff))
        if self.ceiling is not None:
            limit = min(limit, int(self.ceiling))
        return max((position for position in positions if position <= limit), default=None)

    def system_anchor(self, positions: Sequence[int]) -> int | None:
        """Of the ascending checkpoint ``positions``, the last one in the
        system segment: its end, or the chunk end before it where the read is
        not cut there, as in a prompt with pictures."""

        if self.system_end is None:
            return None
        return max((position for position in positions if position <= int(self.system_end)), default=None)

    def front_anchor(self, positions: Sequence[int]) -> int | None:
        """Of the ascending checkpoint ``positions``, the first one in the
        system segment's last grid cell, while no parting place is known
        there. A session in another folder or on the next day, or this one
        after a compaction, leaves in that cell, and would read its rules and
        tools from the first token."""

        end = int(self.system_end or 0)
        cell = (end - PARTING_MIN_TOKENS) // self.grid_tokens * self.grid_tokens
        if cell <= 0 or any(cell <= int(place) <= end for place in self.parting):
            return None
        return next((position for position in positions if cell <= position <= end), None)

    @property
    def first_image_start(self) -> int | None:
        return int(self.image_spans[0][0]) if self.image_spans else None


def _tree_nbytes(value: Any) -> int:
    nbytes = getattr(value, "nbytes", None)
    if isinstance(nbytes, int) and not isinstance(value, (bytes, bytearray)):
        return int(nbytes)
    states = getattr(value, "states", None)
    if states is not None and hasattr(value, "meta_states"):
        return _tree_nbytes(states) + _tree_nbytes(value.meta_states)
    if isinstance(value, dict):
        return sum(_tree_nbytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_tree_nbytes(item) for item in value)
    return 0


def record_nbytes(record: Any) -> int:
    """Bytes one checkpoint holds (its snapshot and hidden row); at least 1,
    so records without arrays still count as one each."""

    snapshot = record[1] if len(record) > 1 else None
    hidden = record[2] if len(record) > 2 else None
    return max(1, _tree_nbytes(snapshot) + _tree_nbytes(hidden))


def budget_bytes_for(records: Iterable[Any], plan: AnchorPlan) -> int:
    """The plan's byte budget, or ``record_count`` checkpoints of the
    largest record present when the caller gave none."""

    if plan.budget_bytes is not None:
        return max(0, int(plan.budget_bytes))
    count = plan.record_count if plan.record_count is not None else default_checkpoint_count()
    largest = max((record_nbytes(record) for record in records), default=1)
    return max(0, int(count)) * largest


def _grid_levels(positions: list[int], grid_tokens: int) -> list[int]:
    """Per ascending position: the coarsest grid level whose cell it is the
    first checkpoint of, or -1 when an earlier checkpoint shares its finest
    cell. Cells of level L are ``grid_tokens * 2**L`` wide and nest, so the
    level is the highest bit where its cell index differs from the previous
    checkpoint's."""

    grid = max(1, int(grid_tokens))
    levels: list[int] = []
    previous: int | None = None
    for position in positions:
        cell = int(position) // grid
        if previous is None:
            levels.append(_FIRST_LEVEL)
        elif cell == previous:
            levels.append(-1)
        else:
            levels.append((cell ^ previous).bit_length() - 1)
        previous = cell
    return levels


def retain_checkpoints(records: Iterable[Any], plan: AnchorPlan) -> list:
    """The checkpoints to keep, ascending by position, within the budget."""

    by_position: dict[int, Any] = {}
    for record in records:
        position = int(record[0])
        if position <= 0 or not plan.admits(position):
            continue
        # A later capture of the same position replaces the earlier one.
        by_position[position] = record
    if not by_position:
        return []
    positions = sorted(by_position)
    newest = positions[-1]
    first_image = plan.first_image_start
    pre_image = (
        [position for position in positions if position <= first_image]
        if first_image is not None
        else []
    )
    turn = (
        [position for position in positions if position <= int(plan.turn_start)]
        if plan.turn_start is not None
        else []
    )
    # A place right in front of the restore point stands in for it: with both kept, a chat lost one of the places spread
    # over its length, and whoever edited an older message read twice as much again.
    restore = plan.restore_point
    if restore is not None and any(0 < int(restore) - int(p) <= NEIGHBOUR_TOKENS for p in plan.parting if int(p) in by_position):
        restore = None
    protected: list[int] = []
    for position in (
        plan.reply_end if reply_end_checkpoint_enabled() else None,
        plan.prompt_end_anchor(positions),
        pre_image[-1] if pre_image else None,
        turn[-1] if turn else None,
        restore,
        plan.system_anchor(positions),
        newest,
        *plan.parting,
        plan.front_anchor(positions),
    ):
        if position is None:
            continue
        position = int(position)
        if position in by_position and position not in protected:
            protected.append(position)
    levels = dict(zip(positions, _grid_levels(positions, plan.grid_tokens)))
    rest = sorted(
        (position for position in positions if position not in protected),
        key=lambda position: (levels[position] < 0, -levels[position], -position),
    )
    budget = budget_bytes_for(by_position.values(), plan)
    kept: list[int] = []
    spent = 0
    for position in (*protected, *rest):
        size = record_nbytes(by_position[position])
        if spent + size > budget:
            continue
        kept.append(position)
        spent += size
    return [by_position[position] for position in sorted(kept)]


class CheckpointSink(list):
    """A prefill's checkpoint list that knows its plan and keeps its budget.

    It is a list, so the prefill loops, ``PromptState`` and the session bank
    take it as one. ``cuts_forwards=False`` marks a sink that may only record
    where the forwards already end: the prefill must not add a chunk edge, a
    tail ladder or an in-forward capture for it. Image prompts get one, so
    their prefill stays exactly what it was before they kept checkpoints.
    """

    def __init__(
        self,
        records: Iterable[Any] = (),
        *,
        plan: AnchorPlan,
        cuts_forwards: bool = True,
    ) -> None:
        super().__init__(records)
        self.plan = plan
        self.cuts_forwards = bool(cuts_forwards)

    def admits(self, position: int) -> bool:
        return self.plan.admits(position)

    def retain(self) -> None:
        self[:] = retain_checkpoints(self, self.plan)

    def pin_reply_end(self, position: int) -> None:
        """Pin an assistant reply-end checkpoint in this sink's retention plan."""
        pos = int(position)
        if pos > 0 and self.admits(pos):
            self.plan = replace(self.plan, reply_end=pos)


def register_reply_end_boundary(
    records: list[Any],
    position: int,
    snapshot: Any,
    hidden: Any = None,
    *,
    plan: AnchorPlan | None = None,
    reply_fold: Any | None = None,
    boundary_aux_state: dict[int, dict[Any, Any]] | None = None,
) -> list[Any]:
    """Record and pin an assistant reply-end checkpoint (e.g. right after ``<|im_end|>``).

    Replaces any older checkpoint at the same ``position``, updates ``reply_end``
    on ``CheckpointSink`` (or applies ``retain_checkpoints`` when ``plan`` is
    given), and optionally attaches a serialized ``ReplyFoldSnapshot`` to
    ``boundary_aux_state[position]``. Respects image-span admission rules and
    ``MTPLX_REPLY_BOUNDARY_FOLD=0``.
    """
    pos = int(position)
    if pos <= 0 or not reply_end_checkpoint_enabled():
        return list(records)
    active_plan = records.plan if isinstance(records, CheckpointSink) else plan
    if active_plan is not None and not active_plan.admits(pos):
        return list(records)
    record = (pos, snapshot, hidden)
    replaced = False
    for idx, existing in enumerate(records):
        if int(existing[0]) == pos:
            records[idx] = record
            replaced = True
            break
    if not replaced:
        records.append(record)
    if isinstance(records, CheckpointSink):
        records.pin_reply_end(pos)
        records.retain()
        result: list[Any] = records
    elif plan is not None:
        updated_plan = replace(plan, reply_end=pos)
        retained = retain_checkpoints(records, updated_plan)
        records[:] = retained
        result = records
    else:
        records.sort(key=lambda item: int(item[0]))
        result = records
    if reply_fold is not None and boundary_aux_state is not None:
        from .qwen4_reply_fold import REPLY_FOLD_AUX_KEY

        slot = dict(boundary_aux_state.get(pos) or {})
        slot[REPLY_FOLD_AUX_KEY] = (
            reply_fold.to_dict() if hasattr(reply_fold, "to_dict") else reply_fold
        )
        boundary_aux_state[pos] = slot
    return result


def checkpoint_coverage(
    records: Iterable[Any],
    *,
    budget_bytes: int | None = None,
    first_image_start: int | None = None,
) -> dict[str, Any]:
    """What a prompt's checkpoints cover, for the request receipt.

    With an image prompt, ``pre_image`` says how close to the first image the
    newest checkpoint before it sits: the most a later turn that changes
    something after the image can restore without re-reading the text.
    """

    records = list(records or ())
    positions = sorted(int(record[0]) for record in records)
    total = sum(record_nbytes(record) for record in records)
    report: dict[str, Any] = {
        "anchors": positions,
        "count": len(positions),
        "bytes": int(total),
        "budget_bytes": (
            int(budget_bytes)
            if budget_bytes is not None
            else budget_bytes_for(records, AnchorPlan())
        ),
    }
    if first_image_start is not None:
        start = int(first_image_start)
        before = [position for position in positions if position <= start]
        anchor = before[-1] if before else None
        report["pre_image"] = {
            "first_image_start": start,
            "anchor": anchor,
            "tokens_to_reread": start - (anchor or 0),
        }
    return report
