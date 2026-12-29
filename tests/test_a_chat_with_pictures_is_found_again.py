"""Every way back into a chat with pictures gives the answer of a fresh read, and no answer sees another picture.

A chat can be left before, between and behind its pictures. The block lane kept places behind the last one only: a chat of
256,231 tokens that had been read in one go had none at its rules and tools, and the shorter chat after its compaction read
54,797 tokens again, 18.5 seconds (26 December 2026). A tiny real model, the real bank, both lanes of a single chat.
"""

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any, NamedTuple

import mlx.core as mx
import pytest

from mtplx import checkpoint_anchors, generation
from mtplx.sampling import SamplerConfig
from mtplx.server import openai
from mtplx.vision.mrope import build_mrope_positions
from mtplx.vision.splice import VisionSplice, vision_bank_key_ids
from tests.test_an_answer_is_kept_up_to_its_last_word import _runs_on_the_processor  # noqa: F401  (fixture)
from tests.test_next_prompt_edge import (  # noqa: F401  (fixtures)
    END, NEWLINE, OPEN_ANSWER, START, SYSTEM, USER, _chat_markers, _message, _words, chat,
)

PAD, CHUNK = 99, 16


class Picture(NamedTuple):
    digest: int
    grid: tuple[int, int, int]
    rows: Any


def _picture(number: int, wide: int = 6) -> Picture:
    mx.random.seed(700 + number)
    rows = mx.random.normal((wide, 64)) * 0.8
    mx.eval(rows)
    return Picture(0x5C4EE45A0F7B1D00 + number, (1, 4, wide), rows)


@pytest.fixture
def pictures(chat, monkeypatch):  # noqa: F811
    """Three pictures of one size and a wider one, and prompts that are read 16 tokens at a time and keep every place."""
    for name, value in (("SUSTAINED_PREFILL", 1), ("PREFILL_CHUNK_SIZE", CHUNK), ("GDN_BOUNDARY_MAX", 32)):
        monkeypatch.setenv(f"MTPLX_{name}", str(value))
    return [_picture(1), _picture(2), _picture(3), _picture(4, wide=8)]


def _prompt(parts):
    """The tokens of ``parts``, texts and pictures, and what the model is given for the pictures."""
    ids, shown = [], [part for part in parts if isinstance(part, Picture)]
    for part in parts:
        ids += [PAD] * len(part.rows) if isinstance(part, Picture) else part
    if not shown:
        return ids, None, ids
    grids = tuple(one.grid for one in shown)
    table, delta = build_mrope_positions(ids, image_token_id=PAD, image_grids=grids, spatial_merge_size=2)
    splice = VisionSplice(
        image_pad_token_id=PAD, embeddings=mx.concatenate([one.rows for one in shown]), image_grids=grids,
        image_digests=tuple(one.digest for one in shown), pad_counts=tuple(len(one.rows) for one in shown),
        mrope_table=mx.array(table, dtype=mx.int32), mrope_delta=int(delta),
    )
    return ids, splice, list(vision_bank_key_ids(ids, splice))


def _ask(chat, parts, *, session="main", bank=True, out=6):  # noqa: F811
    """The answer, and how much of the prompt was found in the bank."""
    ids, splice, keyed = _prompt(parts)
    shared = dict(
        max_tokens=out, sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0), seed=0, stop_token_ids=set(),
        token_callback=None, vision_splice=splice, session_bank=chat.bank if bank else None, session_id=session,
        session_restore_mode="reference", capture_final_state=bank, commit_prompt_state_to_bank=bank,
    )
    if chat.lane == "block":
        result = generation._maybe_generate_block_draft(
            chat.runtime, ids, mode="mtp", prefill_callback=None, smode_session=None, constraint=None,
            first_token_logprobs_top_k=None, speculation_mode="block-drafter", stable_prefix_len=None, **shared,
        )
    else:
        result = generation.generate_ar(chat.runtime, ids, trace_metadata={"stable_prefix_len": None}, **shared)
    if bank:  # as the server does after an answer
        values = openai._generation_final_bank_values(
            SimpleNamespace(runtime=chat.runtime), result.final_state, prompt_ids=keyed, final_token_ids=[*keyed, *result.tokens])
        assert chat.bank.put(
            runtime=chat.runtime, **values, session_id=session, keep_live_ref=True, mtp_history_policy="cycle",
            snapshot_epoch=len(values["token_ids"]), hidden_variant=generation._resolve_runtime_base_hidden_variant(chat.runtime, None),
        ) is not None
    return list(result.tokens), int(result.stats.cached_tokens or 0)


RULES = _message(SYSTEM, _words(80, 1))
ASKED, BETWEEN, BEHIND = _words(30, 2), _words(40, 3), _words(40, 4)
BEFORE = len(RULES) + 3 + len(ASKED)  # where the first picture begins


def _question(first, second, *, asked=ASKED, between=BETWEEN, behind=BEHIND):
    return [RULES, [START, USER, NEWLINE], asked, first, between, second, behind, [END, NEWLINE], OPEN_ANSWER]


def _ways(one, two, other, wide):
    """What is asked after the chat (one, two), and between which tokens it has to go on."""
    second = BEFORE + 6 + len(BETWEEN)
    return {
        "compacted, no pictures": ([RULES, _message(USER, _words(50, 8)), OPEN_ANSWER], len(RULES) - CHUNK, len(RULES) + 3),
        "the pictures taken out": (_question([], []), BEFORE - CHUNK, BEFORE),
        "another first picture": (_question(other, two), BEFORE - CHUNK, BEFORE),
        "a wider first picture": (_question(wide, two), BEFORE - CHUNK, BEFORE),
        "the pictures swapped": (_question(two, one), BEFORE - CHUNK, BEFORE),
        "another second picture": (_question(one, other), second - CHUNK, second),
        "a wider second picture": (_question(one, wide), second - CHUNK, second),
        "another text between": (_question(one, two, between=[*BETWEEN[:20], *_words(20, 9)]), BEFORE + 6, BEFORE + 26),
        "another text behind": (_question(one, two, behind=[*BEHIND[:20], *_words(20, 9)]), second + 6, second + 26),
        "the same again": (_question(one, two), second + 6, 1_000),
    }


@pytest.mark.parametrize("way", _ways(*[None] * 4))
def test_the_chat_goes_on_from_the_last_place_it_shares(chat, pictures, way):  # noqa: F811
    parts, least, most = _ways(*pictures)[way]
    fresh, _ = _ask(chat, parts, bank=False)
    _ask(chat, _question(*pictures[:2]))
    found, reached = _ask(chat, parts)
    assert least <= reached <= most, (way, reached)
    assert found == fresh


@pytest.mark.parametrize("behind", [40, 120, 200])
def test_the_next_turn_goes_on_from_the_end_of_the_last_prompt(chat, pictures, monkeypatch, behind):  # noqa: F811
    """An agent's short call and its result, three times, with as many places as the engine keeps and two pieces to a cell
    of the grid, as in a long chat. The places before the pictures took the one at the prompt's end away."""
    levels = checkpoint_anchors._grid_levels
    monkeypatch.setattr(checkpoint_anchors, "_grid_levels", lambda positions, _grid: levels(positions, 2 * CHUNK))
    monkeypatch.setenv("MTPLX_GDN_BOUNDARY_MAX", str(checkpoint_anchors.DEFAULT_CHECKPOINT_COUNT))
    parts, opened, end = _question(*pictures[:2], behind=_words(behind, 4)), 0, 0
    for turn in range(3):
        fresh, _ = _ask(chat, parts, bank=False)
        found, reached = _ask(chat, parts)
        assert found == fresh and opened <= reached <= end, (turn, opened, reached, end)
        assert START not in found  # a real model never opens a message itself
        end = len(_prompt(parts)[0])
        opened = end - len(OPEN_ANSWER) + 1  # where a chat without pictures goes on
        parts = [*parts, _words(2, 60 + turn), [END, NEWLINE, START, USER, NEWLINE], _words(5, 50 + turn), [END, NEWLINE], OPEN_ANSWER]
    _, back = _ask(chat, [RULES, _message(USER, _words(50, 8)), OPEN_ANSWER])
    assert back > len(RULES) - CHUNK  # and the shorter chat after a compaction still finds its rules


def test_the_pictures_decide_the_answers(chat, pictures):  # noqa: F811
    """Without this the comparisons here could not see a wrong picture."""
    one, two, other, wide = pictures
    asked = [(one, two), (other, two), (one, other), (two, one), (wide, two), (one, wide)]
    assert len({tuple(_ask(chat, _question(*pair), bank=False, out=12)[0]) for pair in asked}) == len(asked)


@pytest.mark.parametrize("seed", range(4))
def test_any_mix_of_chats_and_pictures_gives_the_answers_of_fresh_reads(chat, pictures, seed):  # noqa: F811
    """One bank, several chats that begin alike, pictures that change places, chats that go on and are left and taken up."""
    rng = random.Random(seed)
    chats, seen, found = {}, [], 0
    for step in range(12):
        name = f"chat-{rng.randrange(3)}"
        parts = chats.get(name)
        kind = "new" if parts is None else rng.choice(["next", "next", "picture", "new", "compacted"])
        if kind == "new":
            parts = _question(rng.choice(pictures), rng.choice(pictures))
        elif kind == "compacted":
            parts = [RULES, _message(USER, _words(rng.randint(10, 60), 20 + step)), OPEN_ANSWER]
        elif kind == "picture":
            at = [i for i, part in enumerate(parts) if isinstance(part, Picture)]
            parts = [rng.choice(pictures) if at and i == rng.choice(at) else part for i, part in enumerate(parts)]
        fresh, _ = _ask(chat, parts, bank=False)
        got, reached = _ask(chat, parts, session=name)
        seen.append((name, kind, reached))
        assert got == fresh, (seed, seen)
        found += reached
        shown = [rng.choice(pictures)] if rng.random() < 0.5 else []
        chats[name] = [*parts, got, [END, NEWLINE, START, USER, NEWLINE], *shown, _words(rng.randint(3, 30), 40 + step), [END, NEWLINE], OPEN_ANSWER]
    assert found > 12 * 60, seen  # and it does find them
