# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Which drafter a model uses on this Mac: one table, one function.

A drafter guesses the next tokens and the model checks them all in one pass. There are two:

* ``mtp``, the model's own draft heads, part of every pack;
* ``block-drafter``, a separate DFlash2 model that is its own download.

Everyone who needs to know asks :func:`choose_drafter`: the downloads, the server when it
starts, every request, ``/health``, the receipts and, through the ``optional_drafter`` row of
``mtplx models --check --json``, the app. Nothing else may decide it. To change a default,
change the table and say what measured it; ``tests/test_drafter_choice.py`` walks every row.
"""

from __future__ import annotations

from dataclasses import dataclass

HEADS = "mtp"
BLOCK = "block-drafter"
OFF = "off"
AUTO = "auto"

GIB = 1024**3


@dataclass(frozen=True)
class DrafterRule:
    """One model family. ``default`` is Default mode (exact output), ``s_mode`` is S-Mode."""

    default: str
    s_mode: str
    #: Drafts a round when the model's own heads draft.
    head_drafts: int
    #: Tokens the model checks a round when the block drafter drafts (one more than it drafts):
    #: with tensor units (M5), and without them (M1 to M4). Empty: the family sizes each round.
    block_rows: tuple[int, ...] = (4, 8)
    block_rows_portable: tuple[int, ...] = (4,)
    #: Above temperature 0 in Default mode: the sizes a check may have when it is sized after the draft, by how sure the
    #: drafter is (``block_draft/check_rows.py``). Empty: ``block_rows``, set before the draft.
    sized_rows: tuple[int, ...] = ()
    sized_rows_portable: tuple[int, ...] = ()
    #: Default mode uses the block drafter from this much memory.
    block_from_gib: int = 0
    why: str = ""


DRAFTER_RULES: dict[str, DrafterRule] = {
    # Block drafter against heads, Default mode, 1,024 tokens: +15% to +31% on the M1 to M4 path
    # in all four pack and prompt pairs (10 December), 79.1 against 59.1 tok/s on a real M1 Ultra.
    # Eight rows lose to four without tensor units. On a 36 GB Mac the pack fits with its table on the
    # SSD, and the drafter's half a GB is a third of the room left for the chat: 45,056 tokens with it,
    # 65,536 with the pack's own heads, the smallest room in which every coding client works.
    "qwen4_moe": DrafterRule(
        default=BLOCK, s_mode=BLOCK, head_drafts=2, block_from_gib=48, sized_rows=(2, 4, 8),
        why="the block drafter is faster on this model",
    ),
    # Its tree of candidates is sized round by round (models/inkling/dflash2/tree.py).
    "inkling2_loop": DrafterRule(
        default=BLOCK, s_mode=BLOCK, head_drafts=3, block_from_gib=32,
        block_rows=(), block_rows_portable=(),
        why="the block drafter is faster on this model",
    ),
    # Two drafts from its own heads run 51% to 53% faster than the block drafter on an M5 Max
    # (94.6 against 61.7 tok/s). Tokens a round do not depend on the chip, so M1 to M4 get the
    # same choice, and nobody downloads 1.84 GB that is never used.
    "nemochonk": DrafterRule(
        default=HEADS, s_mode=HEADS, head_drafts=2, block_rows=(4,),
        why="this model's own draft heads are faster than its block drafter",
    ),
    "qwen3_8": DrafterRule(
        default=HEADS, s_mode=BLOCK, head_drafts=3,
        why="on this model the block drafter pays in S-Mode only",
    ),
}

_ALIASES = {
    "qwen4_moe_text": "qwen4_moe",
    "inkling": "inkling2_loop",
    "inkling2": "inkling2_loop",
    "inkling2_loop_text": "inkling2_loop",
    "nemochonk_text": "nemochonk",
    "nemochonk_mtp": "nemochonk",
    "mistral_large5": "nemochonk",
    "mistral_large5_text": "nemochonk",
}
_SPELLINGS = {
    "": AUTO, "auto": AUTO,
    "mtp": HEADS, "dspark": HEADS,
    "block-drafter": BLOCK, "block": BLOCK, "dflash2": BLOCK,
    "off": OFF, "none": OFF, "ar": OFF, "0": OFF, "false": OFF,
}


@dataclass(frozen=True)
class DrafterChoice:
    """The drafter to use, how wide a block-drafter round is, and why, in one plain sentence."""

    drafter: str
    rows: tuple[int, ...]
    why: str
    #: The user picked it. A saved choice always wins over the table.
    pinned: bool = False

    @property
    def uses_block(self) -> bool:
        return self.drafter == BLOCK


def drafter_rule(family: str | None) -> DrafterRule | None:
    """The family's row, or None for a model nobody publishes a block drafter for."""

    name = str(family or "").strip().lower().replace("-", "_")
    return DRAFTER_RULES.get(_ALIASES.get(name, name))


def block_rows(family: str | None, *, tensor_units: bool | None = None) -> tuple[int, ...]:
    """Tokens checked a round when the block drafter drafts for this family on this Mac."""

    rule = drafter_rule(family) or DrafterRule(HEADS, HEADS, 0)
    if tensor_units is None:
        from mtplx.nax_detect import nax_available

        tensor_units = nax_available()
    return rule.block_rows if tensor_units else rule.block_rows_portable


def sized_rows(family: str | None, *, tensor_units: bool | None = None) -> tuple[int, ...]:
    """The sizes a check may have on this Mac when the draft decides, or none."""

    rule = drafter_rule(family) or DrafterRule(HEADS, HEADS, 0)
    if tensor_units is None:
        from mtplx.nax_detect import nax_available

        tensor_units = nax_available()
    return rule.sized_rows if tensor_units else rule.sized_rows_portable


def choose_drafter(
    family: str | None,
    *,
    speculation: str | None = AUTO,
    s_mode: bool = False,
    memory_bytes: int | None = None,
    tensor_units: bool | None = None,
    pack_brings_block: bool = False,
) -> DrafterChoice:
    """The one answer to "which drafter does this launch use?".

    ``speculation`` is the user's own choice when it is not ``auto``, and it wins. Memory and
    chip default to this Mac's (memory clamped by ``--memory-budget``). ``pack_brings_block``:
    a pack outside the table carries a block drafter of its own, which S-Mode uses.
    """

    asked = str(speculation or "").strip().lower().replace("_", "-")
    if asked not in _SPELLINGS:
        raise ValueError(f"unknown drafter {speculation!r}")
    rows = block_rows(family, tensor_units=tensor_units)
    if _SPELLINGS[asked] != AUTO:
        return DrafterChoice(_SPELLINGS[asked], rows, "you chose it", pinned=True)

    rule = drafter_rule(family)
    if rule is None:
        if s_mode and pack_brings_block:
            return DrafterChoice(BLOCK, rows, "this pack brings its own block drafter")
        return DrafterChoice(HEADS, rows, "this model has no block drafter")
    if s_mode:
        return DrafterChoice(rule.s_mode, rows, rule.why)
    if rule.default == BLOCK:
        if memory_bytes is None:
            from mtplx.memory_plan import effective_planning_ram_bytes

            memory_bytes = effective_planning_ram_bytes()
        if (memory_bytes or 0) < rule.block_from_gib * GIB:
            return DrafterChoice(
                HEADS, rows, f"the block drafter needs a Mac with {rule.block_from_gib} GB or more"
            )
    return DrafterChoice(rule.default, rows, rule.why)
