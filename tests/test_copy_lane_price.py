# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""When the copy lane copies: only where it is faster on this Mac, never slower elsewhere, and it does not lose its way.

The answers are real code and prose of this repository, written the way a server would write them. An ordinary round
brings one to three words, more where the text repeats, as the app's log shows. All times are given, nothing is measured.
"""

import math
import random

import pytest

from tests.copy_lane_world import COSTS, WIDTHS, Vocabulary, engine_lane, five_changes, play, repeats, source, speed

#: The M1 as it may be: a wide check costs far more than on the newest chips.
DEAR = {0: 30.0, 4: 45.0, 8: 66.0, 16: 105.0, 32: 180.0, 104: 540.0}
#: A Mac where no copied round ever pays, whatever it keeps.
HOPELESS = {rows: 30.0 if not rows else 60.0 * rows for rows in (0, *WIDTHS)}


def _edit(name: str = "checkpoint_anchors.py", first: int = 40, lines: int = 300) -> tuple[list[int], list[int]]:
    words, text = Vocabulary(), source(name, first, lines)
    return words("Change five things in this file.\n" + text + "\nWrite the whole file.\n"), words(five_changes(text))


def _new_text() -> list[tuple[str, list[int], list[int]]]:
    out = []
    for told, asked in (
        ("loop_guard.py", "thinking_guard.py"),
        ("sampling.py", "errors.py"),
        ("README.md", "CONTRIBUTING.md"),
        ("adaptive.py", "round_depth.py"),
    ):
        words = Vocabulary()
        out.append((f"{asked} beside {told}", words(source(told)), words(source(asked))[:2_500]))
    return out


def check_a_file_written_back_is_much_faster(make) -> None:
    chat, answer = _edit()
    fast, run = speed(make, chat, answer)
    assert fast > 2.5 and run.share > 0.8, (round(fast, 2), round(run.share, 2), run.rows)
    fast, run = speed(make, chat, answer, costs=DEAR)
    assert fast > 1.25, (round(fast, 2), round(run.share, 2), run.rows)


def check_code_repeated_in_one_answer_is_copied_too(make) -> None:
    words, text = Vocabulary(), source("one_copy.py", 120, 70)
    chat = words("Write the batch step we talked about, then improve it.")
    answer = words("Here is a first version:\n" + text + "\nOne step is not logged. The final version:\n" + five_changes(text))
    fast, run = speed(make, chat, answer)
    assert run.share > 0.35 and fast > 1.25, (round(fast, 2), round(run.share, 2), run.rows)


def check_new_text_is_not_slower(make, *, most: float = 0.015) -> None:
    """Twelve runs of luck a text: the drafter here is made up, and four runs differ by a round in a hundred."""
    for costs in (COSTS, DEAR, HOPELESS):
        for name, chat, answer in _new_text():
            _, run = speed(make, chat, answer, seeds=12, costs=costs)
            told = (name, round(run.lost_rounds, 1), round(run.alone_rounds), run.rows, "ordinary costs" if costs is COSTS else "dear")
            assert run.lost_rounds < max(4.0, most * run.alone_rounds), told


def _rows_with_new_values(rng: random.Random) -> dict[str, str]:
    """What people ask for every day: every row like the one before it, and no value the same."""
    names = ["Ana", "Björn", "Chidi", "Dewi", "Emre", "Fatou", "Goran", "Hana", "Ines", "Jorge"]
    some = lambda n: rng.randrange(10**n)
    return {
        "a list of records": "[\n" + ",\n".join(f'  {{"id": {some(5)}, "name": "{rng.choice(names)} {rng.choice(names)}", "price": {some(2)}.{some(2)}, "tags": ["{rng.choice(names).lower()}"]}}' for _ in range(120)) + "\n]",
        "a table": "\n".join(f"| 2026-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d} | {rng.choice(names)} | {some(4)} | {some(2)} % |" for _ in range(160)),
        "numbered steps": "\n".join(f"{i + 1}. **{rng.choice(names)}** checks part {some(3)} and writes down {some(2)} results." for i in range(140)),
        "test data": "\n".join(f'    ("{rng.choice(names).lower()}{some(3)}", {some(3)}, {some(1)}.{some(2)}, {rng.choice(["True", "False"])}),' for _ in range(170)),
    }


def check_rows_with_new_values_are_not_slower(make) -> None:
    """The frame of each row can be copied, its values cannot: a copy breaks two to five times a row."""
    for name, text in _rows_with_new_values(random.Random(6)).items():
        words = Vocabulary()
        chat, answer = words("Make up the data for our test."), words(text)
        for costs in (COSTS, DEAR, HOPELESS):
            _, run = speed(make, chat, answer, seeds=12, costs=costs)
            told = (name, round(run.lost_rounds, 1), round(run.alone_rounds), run.rows, "ordinary costs" if costs is COSTS else "dear")
            assert run.lost_rounds < 0.025 * run.alone_rounds, told


def check_a_copy_that_never_pays_is_left_alone(make) -> None:
    chat, answer = _edit()
    fast, run = speed(make, chat, answer, costs=HOPELESS)
    assert fast > 0.985, (round(fast, 3), run.rows)


def check_wrong_first_guesses_are_corrected(make) -> None:
    """The prices handed in are those of a Mac that another program kept busy, three times too high for the wide rounds, or
    far too low, or none. (Rounds outside the engine set no price, so nothing real makes one size look dearer than that.)"""
    chat, answer = _edit()
    known, _ = speed(make, chat, answer)
    for told in ({**COSTS, 32: 3 * COSTS[32], 104: 3 * COSTS[104]}, {**COSTS, 104: 3 * COSTS[104]}, {**COSTS, 104: 40.0}, None):
        fast, run = speed(make, chat, answer, costs_ms=told)
        assert fast > 0.6 * known, (round(fast, 2), round(known, 2), told, run.rows)


def check_a_busy_mac_does_not_end_copying(make) -> None:
    """Some rounds take four times as long: another program, a hot chip. The lane is told so, and copying goes on.

    A price from the last few rounds alone locks itself out: three slow ones, no copy pays any more, and since none runs
    nothing ever says that the Mac is quick again.
    """
    chat, file = _edit(lines=260)
    answer = file + _new_text()[1][2][:300] + file + _new_text()[1][2][300:600] + file
    flags = repeats(chat, answer)

    def true_ms(widths, clock) -> float:
        lane = make(widths, {rows: COSTS[rows] for rows in (0, *widths)})
        lane.read(chat)
        return play(lane, answer, flags=flags, clock=clock).ms

    alone, rng = play(None, answer, flags=flags).ms, random.Random(2)
    for widths in (WIDTHS, (4, 8), (8,)):  # five sizes, the two of the 35B's narrow checks, one alone
        calm = true_ms(widths, lambda _round, ms: ms)
        for name, clock in {
            "one in ten": lambda _round, ms: ms * (4 if rng.random() < 0.1 else 1),
            "ten in a row": lambda round_, ms: ms * (4 if 8 <= round_ < 18 else 1),
            "the first six": lambda round_, ms: ms * (6 if round_ < 6 else 1),
            "four in a row, once": lambda round_, ms: ms * (4 if 30 <= round_ < 34 else 1),
            "four in a row, now and then": lambda round_, ms: ms * (4 if round_ % 50 > 45 else 1),
        }.items():
            told = true_ms(widths, clock)
            assert alone - told > 0.6 * (alone - calm), (widths, name, round(told / calm, 2), "times as long as on a quiet Mac")


def check_one_stall_does_not_end_copying(make) -> None:
    """Two seconds in which the Mac did something else, in one single round: an ordinary one, a copied one, or the ordinary
    one right after a copy, whose time also says what the way back from a copy costs."""
    chat, answer = _edit(lines=400)
    flags = repeats(chat, answer)

    def share(widths, stalled=None) -> float:
        seen = {"ordinary": 0, "after a copy": 0, "copied": 0}

        def clock(_round, ms):
            kind = "ordinary" if ms == COSTS[0] else "after a copy" if ms == COSTS[0] + 3 else "copied"
            seen[kind] += 1
            return ms + 2_000 if (kind, seen[kind]) == stalled else ms

        lane = make(widths, {rows: COSTS[rows] for rows in (0, *widths)})
        lane.read(chat)
        return play(lane, answer, flags=flags, clock=clock).share

    for widths in (WIDTHS, (4, 8)):
        calm = share(widths)
        for stalled in ((kind, number) for kind in ("ordinary", "after a copy", "copied") for number in (1, 2, 3)):
            assert share(widths, stalled) > 0.85 * calm, (widths, stalled, round(share(widths, stalled), 2), round(calm, 2))


def check_a_slow_answer_does_not_slow_the_next_ones(make) -> None:
    """What rounds cost goes from one answer to the next. If the Mac was busy while one of them copied, the prices say so
    for ever: no copy pays, none runs, and none says that the Mac is quick again."""
    chat, file = _edit(lines=220)
    flags = repeats(chat, file)
    alone = play(None, file, flags=flags).ms
    for widths in (WIDTHS, (4, 8)):
        prices, took = {rows: COSTS[rows] for rows in (0, *widths)}, []
        for number in range(7):
            lane = make(widths, prices)
            lane.read(chat)
            # In the second answer every copied round takes six times as long, an ordinary one as long as ever.
            slow = (lambda _round, ms: ms * 6 if ms not in (COSTS[0], COSTS[0] + 3) else ms) if number == 1 else (lambda _round, ms: ms)
            took.append(play(lane, file, flags=flags, seed=number, clock=slow).ms)
            prices = lane.stats()["costs_ms"]
        saved = [alone - ms for ms in took]
        assert min(saved[4:]) > 0.7 * saved[0], (widths, [round(ms / 1e3, 1) for ms in took], "seconds an answer, without copies", round(alone / 1e3, 1))


def check_a_clock_gone_mad(make) -> None:
    """The Mac slept, the clock went back, a round was not timed: one such value sets no price."""
    chat, answer = _edit(lines=400)
    flags, base = repeats(chat, answer), None
    for odd in (None, 3.6e7, 0.0, -50.0, math.nan, math.inf):
        lane = make(WIDTHS, COSTS)
        lane.read(chat)
        run = play(lane, answer, flags=flags, clock=lambda round_, ms: odd if odd is not None and round_ % 9 == 4 else ms)
        base = base or run.share
        assert run.share > 0.75 * base > 0.6, (odd, round(run.share, 2), round(base, 2))


def check_a_bad_stretch_does_not_end_copying(make) -> None:
    """First a long thought that keeps brushing against the chat and never follows it, then the file. Another engine
    switched copying off at the first miss and never copied the file."""
    chat, file = _edit(lines=300)
    rng, thought = random.Random(4), []
    for _ in range(60):
        at = rng.randrange(len(chat) - 12)
        thought += chat[at : at + 7] + [90_000 + rng.randrange(500) for _ in range(9)]
    lane = make(WIDTHS, COSTS)
    lane.read(chat)
    alone = play(lane, file, flags=repeats(chat, file)).share
    lane = make(WIDTHS, COSTS)
    lane.read(chat)
    run = play(lane, thought + file, flags=repeats(chat, thought + file))
    later = sum(kept for at, _rows, kept in run.drafts if at >= len(thought)) / len(file)
    assert alone > 0.8 and later > 0.85 * alone, (round(later, 2), round(alone, 2))


def check_found_again_after_every_small_change(make) -> None:
    """A name changed in every third line, a line put in, a line left out: the copy goes on a few words later."""
    words = Vocabulary()
    rows = source("loop_guard.py", 60, 150).split("\n")
    chat = words("\n".join(rows))
    for kind in ("renamed", "put in", "left out", "moved"):
        new = list(rows)
        if kind == "renamed":
            new = [row.replace("tokens", "words") if i % 3 == 0 else row for i, row in enumerate(new)]
        elif kind == "put in":
            for at in range(140, 5, -20):
                new[at:at] = ["    # a line that was not there", "    extra = compute(extra)"]
        elif kind == "left out":
            for at in range(140, 5, -20):
                del new[at : at + 2]
        else:
            new = new[75:] + new[:75]
        answer = words("\n".join(new))
        fast, run = speed(make, chat, answer)
        assert run.share > 0.6 and fast > 1.5, (kind, round(run.share, 2), round(fast, 2), run.rows)


def check_it_does_not_flicker(make) -> None:
    """Going back and forth between drafting and copying costs on both sides (72 to 574 times an answer, once)."""
    chat, answer = _edit()
    run = speed(make, chat, answer, seeds=1)[1]
    assert run.switches <= 60, run.switches
    for name, told, asked in _new_text():
        run = speed(make, told, asked, seeds=1)[1]
        assert run.switches <= 0.12 * run.rounds, (name, run.switches, run.rounds)


CHECKS = [value for name, value in sorted(globals().items()) if name.startswith("check_")]


@pytest.mark.parametrize("check", CHECKS, ids=lambda check: check.__name__[6:])
def test_the_engines_lane(check):
    check(engine_lane)
