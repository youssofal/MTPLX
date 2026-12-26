# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""What the copy lane may offer: only words that stand in this chat, in a round that is compiled, and never a control word.

A wrong guess costs time and no word, since the model's own check decides. But a word of another chat, a control word in
the middle of a round, or a round of a size nobody prepared does harm even when it is thrown away.
"""

import random

import mlx.core as mx  # noqa: F401  a draft hands its words over as arrays
import pytest

from tests.copy_lane_world import WIDTHS, Vocabulary, engine_lane, five_changes, play, settled, source, words_of

#: With these prices a copy is worth trying at every chance, so that the lane offers as often as it can.
CHEAP = {0: 100.0, 4: 100.0, 8: 101.0, 16: 102.0, 32: 104.0, 104: 110.0}


def _chat(rng: random.Random, words: int, names: int = 400) -> list[int]:
    """Words with passages that come again, as chats have them."""
    chat = [rng.randrange(1, names) for _ in range(words // 3)]
    while len(chat) < words:
        at, size = rng.randrange(max(1, len(chat) - 60)), rng.randrange(20, 160)
        chat += chat[at : at + size] + [rng.randrange(1, names) for _ in range(rng.randrange(1, 30))]
    return chat[:words]


def _answer(rng: random.Random, chat: list[int], words: int, names: int = 400) -> list[int]:
    out: list[int] = []
    while len(out) < words:
        at, size = rng.randrange(max(1, len(chat) - 10)), rng.randrange(8, 200)
        out += chat[at : at + size] + [rng.randrange(1, names) for _ in range(rng.randrange(1, 12))]
    return out[:words]


def check_a_draft_is_what_the_chat_says(make) -> None:
    offered = 0
    for seed in range(12):
        rng = random.Random(seed)
        chat, held = _chat(rng, rng.choice([40, 300, 2_100, 4_200])), []
        answer = _answer(rng, chat, 300)
        lane = make(WIDTHS, CHEAP)
        lane.read(chat)

        def look(draft, written):
            whole, words = chat + answer[:written], words_of(draft)
            left = len(whole) - draft.at
            assert 0 < draft.at < len(whole), (seed, written, draft.at)
            # A passage that ends inside the draft goes on with itself: a row of blanks, the next line of a table.
            assert words == [whole[draft.at + k % left] for k in range(len(words))], (seed, written, draft.at)
            assert draft.own == (draft.at >= len(chat)), (seed, written)
            held.append(len(words))

        play(lane, answer, look=look, seed=seed)
        offered += sum(held)
    assert offered > 1_500, f"only {offered} words offered: the check has hardly looked at anything"


def check_a_round_has_a_compiled_size_and_fits(make) -> None:
    rng, seen = random.Random(5), set()
    chat = _chat(rng, 3_000)
    answer = _answer(rng, chat, 900)
    for widths in ((8,), (4, 8), WIDTHS):
        lane, at = make(widths, {rows: CHEAP[rows] for rows in (0, *widths)}), 0
        lane.read(chat)
        while at < len(answer):
            room = rng.choice([0, 1, 2, 3, 4, 7, 8, 9, 20, 33, 103, 104, 200])
            draft = lane.propose(room)
            if draft is None:
                lane.ordinary(1, 100.0)
                lane.wrote(answer[at : at + 1])
                at += 1
                continue
            words = words_of(draft)
            assert draft.rows in widths and draft.rows == len(words) + 1 and draft.rows <= room, (draft.rows, len(words), room)
            assert draft.ids(answer[at - 1]).tolist() == [[answer[at - 1], *words]]
            seen.add(draft.rows)
            kept = next((k for k, word in enumerate(words) if answer[at + k : at + k + 1] != [word]), len(words))
            lane.result(draft.rows, kept, 100.0)
            lane.wrote(answer[at : at + kept + 1])
            at += kept + 1
    assert seen >= {4, 8, 16, 32}, seen


def check_a_draft_as_a_sampled_check_reads_it(make) -> None:
    lane, passage = make(WIDTHS, CHEAP), list(range(50, 170))
    lane.read(passage + [1, 2, 3] + passage[:20])
    draft = settled(lane).propose(16)
    for support in (1, 2, 20):
        ids, mass = draft.mass(support)
        assert ids.shape == mass.shape == (draft.rows - 1, support)
        for row, chances, word in zip(ids.tolist(), mass.tolist(), words_of(draft)):
            assert len(set(row)) == support, "a word stands twice in a row of the drafter"
            assert chances[row.index(word)] == 1.0 and sum(chances) == 1.0


def check_control_words_end_a_passage(make) -> None:
    """Template marks, tool tags, the end of thinking and image places are never offered, and nothing behind them."""
    control = 1_000
    marks = [control, control + 7, control + 23]
    rng = random.Random(9)
    turn = [rng.randrange(1, 900) for _ in range(40)]
    chat: list[int] = []
    for _ in range(12):
        chat += [marks[0], *turn, marks[1], *([marks[2]] * 300), *turn[:25], marks[0]]
    answer = [*turn, marks[1], *turn[:25], marks[0], *turn, *turn]
    lane, offered = make(WIDTHS, CHEAP, control=control), []
    lane.read(chat)

    def look(draft, _written):
        offered.append(words_of(draft))
        assert max(offered[-1]) < control, "a control word was offered"

    play(lane, answer, look=look)
    assert sum(map(len, offered)) > 60, "nothing was offered at all"


def check_words_of_another_chat_never_come(make) -> None:
    """Two chats begin the same way and go on differently, each with words the other does not have. An edited message, a
    branch, a summary in place of the chat, and an agent that shares the beginning of another one."""
    rng, asked = random.Random(3), 0
    common = _chat(rng, 2_500)
    for round_ in range(6):
        own = [[rng.randrange(100_000 * (k + 1), 100_000 * (k + 1) + 60) for _ in range(rng.choice([5, 500, 2_300]))] for k in range(3)]
        bridge = common[-30:]
        lane = make(WIDTHS, CHEAP)
        for k in (0, 1, 0, 2, 1, 2):
            chat = common + bridge + own[k] + bridge
            lane.read(chat)
            others = {word for j in range(3) if j != k for word in own[j]}

            def look(draft, _written):
                assert not others & set(words_of(draft)), f"round {round_}: a word of another branch was offered"

            answer = (bridge + own[k][:40] + bridge + common[100:180] + own[k][:5])[:160]
            asked += play(lane, answer, look=look).rounds
        lane.read(common[:1_000])
        gone = {word for branch in own for word in branch}
        play(lane, common[200:300], look=lambda draft, _written: _none_of(gone, draft))
    assert asked > 300, asked


def _none_of(gone: set[int], draft) -> None:
    assert not gone & set(words_of(draft)), "a word that is no longer in the chat was offered"


def check_words_taken_back_are_gone(make) -> None:
    """A round that failed, a stop in the middle, a loop that is cut off: those words never happened."""
    rng = random.Random(7)
    for size in (30, 2_040, 2_048, 2_050, 4_100):  # around the places where a store of fixed blocks begins a new one
        chat = _chat(rng, size)
        lane, kept = make(WIDTHS, CHEAP), []
        lane.read(chat)
        for step in range(30):
            lane.propose(104)
            good, bad = [rng.randrange(1, 400) for _ in range(6)], [rng.randrange(50_000, 50_020) for _ in range(rng.choice([1, 7, 40]))]
            lane.ordinary(len(good) + len(bad), 100.0)
            lane.wrote(good + bad)
            lane.rewind(len(bad))
            kept += good
            draft = lane.propose(104)
            whole = chat + kept
            if draft is not None:
                words, left = words_of(draft), len(whole) - draft.at
                assert max(words) < 50_000, (size, step, "a word that was taken back was offered")
                assert words == [whole[draft.at + k % left] for k in range(len(words))], (size, step)
            lane.ordinary(1, 100.0)


def check_the_same_words_get_the_same_choice(make) -> None:
    """An answer that can be asked for again, with a seed or at temperature 0: the clock may not decide which rounds copy,
    as long as a wide check may round differently from a narrow one."""
    words = Vocabulary()
    chat = words(source("checkpoint_anchors.py"))
    answer = words(five_changes(source("checkpoint_anchors.py", 100, 90)))
    runs = []
    for k in range(4):
        rng = random.Random(k)
        lane = make(WIDTHS, None, steady=True)
        lane.read(chat)
        runs.append(play(lane, answer, seed=1, clock=lambda _round, ms: ms * rng.uniform(0.2, 9.0)).drafts)
    assert runs[0], "nothing was copied"
    assert all(run == runs[0] for run in runs), [len(run) for run in runs]


def check_a_dud_does_not_come_back(make) -> None:
    """The model refuses the first word and the grammar throws the replacement away: the round writes nothing. The same
    draft at the same place would come again for ever."""
    lane, passage = make(WIDTHS, CHEAP), list(range(50, 170))
    lane.read(passage + [1, 2, 3] + passage[:20])
    settled(lane)
    offers = 0
    for _ in range(12):
        draft = lane.propose(104)
        if draft is None:
            break
        offers += 1
        lane.result(draft.rows, 0, 100.0)
        lane.wrote([])
    assert 1 <= offers <= 4, f"the same dud was offered {offers} times in a row"


def check_odd_chats(make) -> None:
    """The empty chat, one word, the largest number a word can have, a chat shorter than any round."""
    for chat in ([], [5], [5, 5], [2**31 - 1] * 9, list(range(1, 5)), (1, 2, 3)):
        lane = make(WIDTHS, CHEAP)
        lane.read(chat)
        assert lane.propose(0) is None
        for word in (5, 5, 5, 6, 5, 5, 5, 6, 5, 5):
            lane.propose(104)
            lane.ordinary(1, 100.0)
            lane.wrote([word])
        lane.rewind(10)
        lane.rewind(0)
        lane.propose(104)
        lane.stats()


CHECKS = [value for name, value in sorted(globals().items()) if name.startswith("check_")]


@pytest.mark.parametrize("check", CHECKS, ids=lambda check: check.__name__[6:])
def test_the_engines_lane(check):
    check(engine_lane)
