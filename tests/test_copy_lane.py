# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The copy lane against slow, plain code: what it finds, what it must never invent, and what a chat shares."""

from __future__ import annotations

import gc
import math
import random
import re

import pytest

from mtplx import _engine

SPAN = 5  # words that make a match when the tokens are not known as text
MARKS = 12  # marks that do when they are

# A tiny vocabulary: every byte, then some longer pieces, then two control tokens.
PIECES = [bytes([i]) for i in range(256)] + [
    p.encode()
    for p in (
        "return", " return", "self", " self", "def", " def", "value", " value", " =", " +", "name", " name", "    ", "       ",
        "\\n", '\\"', '"', "):\n", ")\n", "\n\n", "import", " import", "print", "foo", "bar", " in", " for", "\u2192", "   ", "\t",
    )
]
PIECES = list(dict.fromkeys(PIECES))
CONTROL = len(PIECES)
OPEN, CLOSE = CONTROL, CONTROL + 1


@pytest.fixture(scope="module")
def speller():
    return _engine.CopySpeller([*PIECES, None, None])


def text_of(words):
    return b"".join(PIECES[w] if w < CONTROL else b"<|>" for w in words)


def lane_of(widths=(4, 8), **more):
    return _engine.CopyLane(widths, **more)


def settle(lane, tokens=3, ms=10.0):
    """Two ordinary rounds, so that the lane has a price to compare with."""
    for _ in range(2):
        lane.ordinary(tokens, ms)


def write(lane, words, step=4):
    """An answer goes on in ordinary rounds; the lane looks at each and learns how well its passages hold."""
    for i in range(0, len(words), step):
        lane.propose(8)
        lane.wrote(words[i : i + step])


# ---- without a vocabulary: the very same words


def longest_match(words, at):
    """Words before `at` that are the same as at the end."""
    same = 0
    while same < at and words[at - 1 - same] == words[len(words) - 1 - same]:
        same += 1
    return same


@pytest.mark.parametrize("seed", range(12))
def test_a_passage_is_never_missed_and_never_invented(seed):
    rng = random.Random(seed)
    alphabet = rng.choice((3, 8, 40, 1000))
    words = [rng.randrange(alphabet) for _ in range(rng.choice((0, 1, 4, 6, 200)))]
    lane = lane_of(control=5000)
    lane.read(words)
    for _ in range(150):
        # New words, and now and then a passage from before.
        if len(words) > 20 and rng.random() < 0.5:
            start = rng.randrange(len(words) - 10)
            new = words[start : start + rng.randrange(1, 12)]
        else:
            new = [rng.randrange(alphabet) for _ in range(rng.randrange(1, 5))]
        words += new
        lane.wrote(new)
        lane.propose(8)
        at, agreed = lane.passage
        places = [i for i in range(SPAN, len(words)) if words[i - SPAN : i] == words[-SPAN:]]
        if at:
            assert at < len(words) and words[at - 1] == words[-1]
            assert longest_match(words, at) >= min(agreed, 1)
        else:
            assert not places, "a passage of five equal words was missed"


def test_the_place_that_agrees_furthest_wins_and_then_the_newest():
    tail = list(range(100, 130))
    chat = [*tail, 1, 2, 3, *tail[10:], 4, 5, 6, *tail[10:], 7, 8, 9]
    lane = lane_of(control=5000)
    lane.read([50, 51, *chat])
    lane.wrote([60, *tail[20:]])
    lane.propose(8)
    assert lane.passage[0] == 2 + len(chat) - 3  # behind the newest of three equal places
    lane = lane_of(control=5000)
    lane.read([50, 51, *chat])
    lane.wrote([51, *tail[:25]])
    lane.propose(8)
    assert lane.passage[0] == 2 + 25  # only the first one goes back that far


@pytest.mark.parametrize("words", [0, 1, 5, 2047, 2048, 2049, 4096, 9000])
def test_every_length_of_chat_can_be_read_grown_and_taken_back(words):
    rng = random.Random(words)
    chat = [rng.randrange(4000) for _ in range(words)]
    lane = lane_of(control=5000)
    lane.read(chat)
    assert len(lane) == words
    more = [rng.randrange(4000) for _ in range(2500)]
    lane.wrote(more)
    lane.rewind(2500)
    assert len(lane) == words
    lane.rewind(min(words, 2100))
    lane.read(chat + more)  # the whole chat again, of which it still holds a part
    assert len(lane) == words + 2500
    probe = (chat + more)[-900:-880]
    lane.wrote(probe)
    lane.propose(8)
    assert lane.passage[0] == words + 2500 - 880


def test_reading_again_keeps_the_common_beginning_and_drops_the_rest():
    lane = lane_of(control=5000)
    lane.read(list(range(3000)))
    lane.read([*range(2500), *range(4000, 4100)])
    assert len(lane) == 2600
    lane.wrote(list(range(2600, 2610)))  # words only the first version held
    lane.propose(8)
    assert lane.passage == (0, 0)
    lane.wrote(list(range(4000, 4006)))
    lane.propose(8)
    assert lane.passage[0] == 2506


def test_ids_come_as_a_list_a_tuple_or_64_bit_numbers():
    from array import array

    chat = list(range(100, 200))
    for given in (chat, tuple(chat), array("q", chat)):
        lane = lane_of(control=5000)
        lane.read(given)
        assert len(lane) == 100
    with pytest.raises(TypeError):
        lane.read(array("d", [1.0]))
    with pytest.raises(ValueError):
        lane.read([2**40])


def test_control_tokens_end_a_passage_and_are_never_copied():
    lane = lane_of((4, 8), control=5000)
    settle(lane)
    lane.read([1, 2, 3, 4, 5, 6, 7, 8, 5001, 9, 10, 11])
    lane.wrote([1, 2, 3, 4, 5, 6])
    draft = lane.propose(8)
    assert draft is None or (draft.left == 2 and 5001 not in draft.tokens)
    lane.wrote([7, 8])
    assert lane.propose(8) is None  # what follows is a border
    lane.wrote([5001, 9, 10])
    assert lane.passage == (0, 0)


def test_a_repeated_pattern_goes_on_past_the_end_of_the_answer():
    lane = lane_of((8,), control=5000)
    settle(lane)
    lane.read([9])
    lane.wrote([1, 2, 3] * 10)
    draft = lane.propose(8)
    assert draft.tokens == [1, 2, 3, 1, 2, 3, 1]
    assert draft.own


# ---- one index for every chat with the same beginning


def test_chats_with_the_same_beginning_share_and_never_see_each_other():
    rng = random.Random(3)
    common = [rng.randrange(4000) for _ in range(3 * 2048 + 100)]
    ours, theirs = [rng.randrange(4000) for _ in range(5000)], [rng.randrange(4000) for _ in range(5000)]
    before = _engine.copy_blocks()
    first, second = lane_of(control=5000), lane_of(control=5000)
    first.read(common + ours)
    held = _engine.copy_blocks() - before
    second.read(common + theirs)
    assert held == 5 and _engine.copy_blocks() - before == held + 2  # three common blocks stand once
    for lane, own, other in ((first, ours, theirs), (second, theirs, ours)):
        for start in range(0, 4900, 97):
            lane.wrote(other[start : start + 12])
            lane.propose(8)
            assert lane.passage == (0, 0), "words of the other chat were found"
        lane.wrote(own[300:320])
        lane.propose(8)
        assert lane.passage[0] == len(common) + 320


def test_the_index_goes_with_the_last_chat_that_keeps_it():
    rng = random.Random(4)
    chat = [rng.randrange(4000) for _ in range(5 * 2048)]
    before = _engine.copy_blocks()
    lane = lane_of(control=5000)
    lane.read(chat)
    kept = lane.chat()
    assert len(kept) == len(chat)
    del lane
    gc.collect()
    assert _engine.copy_blocks() - before == 5
    again = lane_of(control=5000)
    again.read([*chat, 1, 2, 3])
    assert _engine.copy_blocks() - before == 5
    # A saved chat that goes on from there takes what stands and files nothing itself.
    longer = _engine.copy_chat([*chat[: 3 * 2048], *range(5000)])
    assert len(longer) == 3 * 2048 and _engine.copy_blocks() - before == 5
    assert _engine.copy_chat(list(range(5000))) is None
    del again, kept
    gc.collect()
    assert _engine.copy_blocks() - before == 3
    del longer
    gc.collect()
    assert _engine.copy_blocks() == before


# ---- with a vocabulary: the same passage in another writing


def marks_of(text: bytes) -> bytes:
    """Slow and plain: the text without blanks, escapes, line numbers and diff signs."""
    out = []
    # Line ends and tabs may be written as escapes, any number of times over.
    text = re.sub(rb"\\+[nr]", b"\n", text)
    text = re.sub(rb"\\+t", b"\t", text)
    text = re.sub(rb"\\+", b"", text)
    for i, line in enumerate(re.split(rb"[\n\r]", text)):
        if i:
            line = re.sub(rb"^[ \t+\->]*(?:\d{1,8}(?:\t|\||:|\xe2\x86\x92)[ \t+\->]*)?", b"", line)
        out.append(re.sub(rb"[ \t]", b"", line))
    return b"".join(out)


@pytest.mark.parametrize("cut, text, pieces", [
    ({}, "foo  bar 123 x\n\n  y()\n", ["foo", " ", " bar", " ", "1", "2", "3", " x", "\n\n", " ", " y", "()\n"]),
    ({}, "it's don't x_y", ["it", "'s", " don", "'t", " x", "_y"]),
    ({"digits": 3}, "1234567", ["123", "456", "7"]),
    ({"digits": 3, "grouped": True}, "1234567 12", ["1", "234", "567", " ", "12"]),
    ({"digits": 3, "cased": True}, "fooBar HTTPServer.get", ["foo", "Bar", " HTTPServer", ".get"]),
    ({"digits": 0}, "    foo(12) bar\n\n x", ["    foo(12)", " bar", "\n\n", " x"]),
])
def test_a_text_is_cut_the_way_the_vocabulary_says(cut, text, pieces):
    known = list(dict.fromkeys([bytes([i]) for i in range(256)] + [p.encode() for p in pieces]))
    speller = _engine.CopySpeller([*known, None], **cut)
    assert [speller.text(word).decode() for word in speller.spell(text.encode())] == pieces


def test_pieces_come_from_a_tokenizers_own_vocabulary():
    gpt2 = _engine.CopySpeller.of({"a": 0, "\u0120a": 1, "\u010a": 2, "\u00c3\u00a9": 3, "<|end|>\u4e00": 4})
    assert [gpt2.text(i) for i in range(5)] == [b"a", b" a", b"\n", "\u00e9".encode(), b""]
    blanks = _engine.CopySpeller.of({"\u2581a": 0, "<0x0A>": 1, "\u2581\u2581": 2}, byte_level=False, digits=0)
    assert [blanks.text(i) for i in range(3)] == [b" a", b"\n", b"  "]


def spelled(speller, text):
    return speller.spell(text.encode() if isinstance(text, str) else text)


@pytest.mark.parametrize("seed", range(8))
def test_a_passage_in_another_writing_is_found_by_its_marks(speller, seed):
    rng = random.Random(100 + seed)
    names = ["alpha", "beta", "gamma", "delta", "foo", "bar", "value", "name", "self"]
    lines = [f"{' ' * rng.choice((0, 4, 8))}{rng.choice(names)}{rng.randrange(999)} = {rng.choice(names)}({rng.randrange(99)})" for _ in range(80)]
    writings = {
        "numbers": "\n".join(f"{i + 1:6d}\u2192{line}" for i, line in enumerate(lines)),
        "tabs": "\n".join(f"{i + 1}\t{line}" for i, line in enumerate(lines)),
        "diff": "\n".join("+" + line for line in lines),
        "json": '{"content": "' + "\\n".join(lines) + '"}',
    }
    for name, shown in writings.items():
        lane = lane_of(speller=speller)
        chat = [OPEN, *spelled(speller, shown), CLOSE]
        lane.read(chat)
        part = "\n".join(lines[20:24])
        lane.wrote([*spelled(speller, "Here:\n" + part)])
        lane.propose(8)
        at, _ = lane.passage
        assert at, name
        ours, source = marks_of(b"x\n" + part.encode()), marks_of(b"x\n" + text_of(chat[1 : at + 1]))
        assert source.endswith(ours[-MARKS:]) or marks_of(text_of(chat[1:at])).endswith(ours[-MARKS:]), name


WRITINGS = {
    # what the chat shows, what the answer has written of it, how it must go on
    "a numbered listing": ("     1\u2192def foo(self):\n     2\u2192    value = name\n     3\u2192    return value\n", "x\ndef foo(self):\n    value =", " name\n    return value\n"),
    "numbers with a tab": ("1\tdef foo(self):\n2\t    value = name\n3\t    return value\n", "x\ndef foo(self):\n    value =", " name\n    return value\n"),
    "numbers with a colon": ("1: def foo(self):\n2:     value = name\n3:     return value\n", "x\ndef foo(self):\n    value =", " name\n    return value\n"),
    "into a JSON string": ('def foo(self):\n    print("bar")\n    return value\n', '{"text": "def foo(self):\\n    print(\\"', 'bar\\")\\n    return value\\n'),
    "into a JSON string, first line": ('def foo(self, name, value):\n    print("bar")\n', '{"text": "def foo(self, name,', ' value):\\n    print(\\"bar\\")\\n'),
    "out of a JSON string": ('{"text": "def foo(self):\\n    print(\\"bar\\")\\n    return value\\n    import name"}', "x\ndef foo(self):\n    print(", '"bar")\n    return value\n    import name'),
    "into added lines": ("def foo(self):\n    value = name\n    return value\n", "x\n+def foo(self):\n+    value =", " name\n+    return value\n+"),
    "added lines into a file": ("@@\n+def foo(self):\n+    value = name\n+    return value\n", "x\ndef foo(self):\n    value =", " name\n    return value\n"),
    "deeper in": ("def foo(self):\n    value = name\n    return value\n", "x\n    def foo(self):\n        value =", " name\n        return value\n    "),
    "less deep": ("        def foo(self):\n            value = name\n            return value\n", "x\n    def foo(self):\n        value =", " name\n        return value\n"),
}


@pytest.mark.parametrize("name", WRITINGS)
def test_the_answer_goes_on_in_its_own_writing(speller, name):
    shown, written, expected = WRITINGS[name]
    lane = lane_of(speller=speller)
    lane.read([OPEN, *spelled(speller, "files\n" + shown), CLOSE])
    lane.wrote(spelled(speller, written))
    lane.propose(64)
    ahead = text_of(lane.forecast()).decode()
    assert ahead and expected.startswith(ahead) or ahead.startswith(expected), (ahead, expected)


@pytest.mark.parametrize("change", ["replaced", "added", "dropped"])
def test_after_a_small_change_the_passage_is_found_again(change):
    rng = random.Random(9)
    source = [rng.randrange(1000, 4000) for _ in range(400)]
    lane = lane_of((8,), control=5000)
    lane.read(source)
    lane.wrote(source[50:110])
    lane.propose(8)
    assert lane.passage == (110, 40)  # it looks back forty words
    skip, new = {"replaced": (1, [7]), "added": (0, [7, 8]), "dropped": (2, [])}[change]
    lane.wrote([*new, *source[110 + skip : 112 + skip]])
    lane.propose(8)
    at, agreed = lane.passage
    assert at == 112 + skip and agreed >= 10  # two words were enough, and its old length counts in part


# ---- the price


def test_nothing_is_copied_before_two_ordinary_rounds_and_none_when_it_costs_more():
    chat = list(range(100, 1100))
    lane = lane_of((8,), control=5000)
    lane.read(chat)
    write(lane, chat[:40])
    assert lane.propose(8) is None
    settle(lane)
    assert lane.propose(8).rows == 8
    dear = lane_of((8,), costs_ms={0: 10.0, 8: 60.0}, control=5000)
    dear.read(chat)
    write(dear, chat[:40])
    settle(dear)
    assert dear.propose(8) is None


def test_width_follows_the_length_of_the_match_and_what_is_left():
    chat = list(range(100, 1100))
    costs = {0: 20.0, 4: 16.0, 8: 18.0, 32: 40.0, 104: 80.0}
    lane = lane_of((4, 8, 32, 104), costs_ms=costs, control=5000)
    lane.read([*chat, 5000])
    settle(lane, 4, 20.0)
    write(lane, chat[:6])
    first = lane.propose(200)
    assert first is None or first.rows <= 8  # six words are no reason to open wide
    write(lane, chat[6:300])
    draft = lane.propose(200)
    assert draft.rows == 104 and draft.tokens == chat[300:403]
    assert lane.propose(40).rows == 32  # never more rows than there is room for
    write(lane, chat[300:995])
    last = lane.propose(200)
    assert last is None or last.rows <= 8  # five words are left


def test_a_wide_round_that_breaks_does_not_close_the_copy():
    chat = list(range(100, 3100))
    lane = lane_of((8, 32), costs_ms={0: 20.0, 8: 18.0, 32: 40.0}, control=5000)
    lane.read(chat)
    settle(lane, 4, 20.0)
    write(lane, chat[:200])
    draft = lane.propose(200)
    assert draft.rows == 32
    lane.wrote([*draft.tokens[:2], 7])
    lane.result(32, 2, 40.0)
    for i in (203, 207):
        lane.propose(200)
        lane.wrote(chat[i : i + 4])
        lane.ordinary(4, 20.0)
    assert lane.propose(200) is not None  # eight words on, it copies again


def test_a_copy_stops_where_it_began_unless_the_text_goes_round():
    first = list(range(100, 160))
    lane = lane_of((4, 8, 32, 104), costs_ms={0: 20.0, 4: 16.0, 8: 18.0, 32: 40.0, 104: 80.0}, control=5000)
    lane.read([5000])
    settle(lane, 4, 20.0)
    write(lane, [1, 2, *first, 3, 4, 5, 6, *first[:30]])
    # Thirty words more, four between, and then the copy would copy itself.
    draft = lane.propose(200)
    assert draft.own and draft.rows == 32


def test_the_same_words_get_the_same_choice_when_the_clock_must_not_count():
    chat = list(range(100, 1100))
    chosen = []
    for ms in (5.0, 500.0):
        lane = lane_of((4, 8, 32), costs_ms={0: 20.0, 4: 16.0, 8: 18.0, 32: 40.0}, control=5000, steady=True)
        lane.read(chat)
        rows, at = [], 30
        write(lane, chat[:at])
        for _ in range(12):
            draft = lane.propose(100)
            step = draft.rows if draft else 3
            rows.append(step)
            lane.wrote(chat[at : at + step])
            at += step
            lane.result(step, step - 1, ms) if draft else lane.ordinary(step, ms)
        chosen.append(rows)
    assert chosen[0] == chosen[1]


def test_a_copied_round_that_wrote_nothing_is_not_tried_again_there():
    chat = list(range(100, 1100))
    lane = lane_of((8,), control=5000)
    lane.read(chat)
    write(lane, chat[:40])
    settle(lane)
    assert lane.propose(8).rows == 8
    lane.result(8, 0, 12.0)  # and the word of the check itself was not allowed either
    assert lane.propose(8) is None
    lane.wrote(chat[40:41])
    assert lane.propose(8).rows == 8


def test_figures_add_up():
    chat = list(range(100, 1100))
    lane = lane_of((8,), control=5000)
    lane.read(chat)
    write(lane, chat[:40])
    settle(lane)
    lane.wrote(lane.propose(8).tokens)
    lane.result(8, 7, 12.0)
    assert 8 not in lane.stats()["costs_ms"]  # one time alone says little
    draft = lane.propose(8)
    lane.wrote([*draft.tokens[:5], 7])
    lane.result(8, 5, 12.0)
    stats = lane.stats()
    assert (stats["rounds"], stats["drafted"], stats["kept"], stats["by_rows"]) == (2, 14, 12, {8: (2, 12)})
    assert stats["costs_ms"][0] == 10.0 and stats["costs_ms"][8] == pytest.approx(12.0)
    assert -24 < stats["ms_saved"] < 14 / 3 * 10 - 24  # beside a passage an ordinary round brings more than its three words


@pytest.mark.parametrize("odd", [None, 0.0, -5.0, float("nan"), float("inf")])
def test_a_time_that_is_none_changes_no_price(odd):
    chat = list(range(100, 1100))
    lane = lane_of((8,), costs_ms={0: 10.0, 8: 12.0}, control=5000)
    lane.read(chat)
    write(lane, chat[:40])
    settle(lane)
    for at in (40, 48):
        assert lane.propose(8).rows == 8
        lane.wrote(chat[at : at + 8])
        lane.result(8, 7, odd)
    lane.ordinary(3, odd)
    assert lane.propose(8).rows == 8


def test_a_width_that_looked_dear_on_a_busy_mac_is_tried_again():
    chat = list(range(100, 4100))
    lane = lane_of((8,), control=5000)
    lane.read(chat)
    settle(lane)
    write(lane, chat[:40])
    at, copied = 40, []
    for _ in range(120):
        draft = lane.propose(8)
        step = draft.rows if draft else 3
        copied.append(draft is not None)
        lane.wrote(chat[at : at + step])
        at += step
        lane.result(8, 7, 50.0 if len(copied) < 20 else 9.0) if draft else lane.ordinary(3, 10.0)
    assert copied[0] and sum(copied[:20]) <= 3  # five times as slow as usual: not worth it
    assert all(copied[80:])  # looked at again, quick again, and it stays


def test_one_stall_does_not_end_copying():
    """The Mac did something else for a second in one round, also in the first one after a copy ended."""
    chat = list(range(100, 4100))
    for stalled in ("never", "after a copy", "copied"):
        lane = lane_of((8,), control=5000)
        lane.read(chat)
        settle(lane)
        write(lane, chat[:40])
        at, copied, before = 40, 0, ""
        for number in range(200):
            draft = lane.propose(8)
            now = "copied" if draft else "after a copy" if before == "copied" else "ordinary"
            ms = {"copied": 9.0, "after a copy": 11.0, "ordinary": 10.0}[now] + (1000.0 if now == stalled else 0.0)
            stalled = "" if now == stalled else stalled
            words = [4500 + number] if number % 10 == 9 else chat[at : at + (8 if draft else 3)]  # now and then another word
            at, copied, before = at + len(words), copied + bool(draft), now
            lane.wrote(words)
            lane.result(8, len(words) - 1, ms) if draft else lane.ordinary(len(words), ms)
        assert stalled in ("", "never") and copied > 140, (stalled, copied)


def test_a_table_is_copied_up_to_its_values():
    """Every row begins like the row above it and has values of its own: after a few rows no copy starts at a value."""
    rng, lane = random.Random(3), lane_of(control=5000)
    settle(lane)
    values = iter([rng.randrange(1000, 4000) for _ in range(120)])
    words = [word for _ in range(60) for word in (1, 2, 3, 4, 5, 6, next(values), 7, 8, 9, 10, 11, next(values))]
    at, wrong, kept_words = 0, 0, 0
    while at < len(words):
        draft = lane.propose(8)
        kept = next((k for k, word in enumerate(draft.tokens) if words[at + k : at + k + 1] != [word]), len(draft)) if draft else 0
        step = words[at : at + (kept + 1 if draft else 3)]
        if at > 10 * 13:
            wrong, kept_words = wrong + (draft is not None and not kept), kept_words + kept
        at += len(step)
        lane.wrote(step)
        lane.result(draft.rows, kept, 9.0 if draft.rows == 8 else 7.0) if draft else lane.ordinary(len(step), 10.0)
    assert wrong <= 2 and kept_words > 200, (wrong, kept_words)


def test_the_draft_as_the_check_reads_it():
    chat = list(range(100, 1100))
    lane = lane_of((8,), control=5000)
    lane.read(chat)
    write(lane, chat[:40])
    settle(lane)
    draft = lane.propose(8)
    assert draft.ids(139).tolist() == [[139, *draft.tokens]]
    ids, mass = draft.mass(4)
    assert ids.shape == mass.shape == (7, 4)
    assert ids[:, 0].tolist() == draft.tokens and mass.tolist() == [[1.0, 0.0, 0.0, 0.0]] * 7
    assert all(len(set(row)) == 4 for row in ids.tolist())
    invented = _engine.CopyDraft([5, 6, 4999], 5000)
    assert (invented.rows, len(invented)) == (4, 3) and invented.ids(1).tolist() == [[1, 5, 6, 4999]]
    assert invented.mass(2)[0].tolist() == [[5, 6], [6, 7], [4999, 0]]


def test_a_copied_word_stands_as_often_as_the_sampler_would_have_drawn_it():
    """Over every value the two draws can take, the word that comes out has the sampler's own odds: neither the
    likeliest word nor a rare one gains by being offered."""
    import collections

    import mlx.core as mx

    from mtplx.kernels import sampler_law
    from mtplx.sampling import SamplerConfig

    vocab, ids, odds = 16, [7, 3, 9, 4, 1], [0.5, 0.25, 0.125, 0.0625, 0.0625]
    scores = [math.log(dict(zip(ids, odds)).get(word, 0.0) or 1e-300) for word in range(vocab)]
    coins, draws = 16, 60
    numbers = [((coin + 0.5) / coins, (draw + 0.5) / draws) for coin in range(coins) for draw in range(draws)]
    many = lambda one: mx.repeat(one[None], len(numbers), axis=0)
    law = many(sampler_law.laws([SamplerConfig(temperature=1.0, top_p=1.0, top_k=0)])[0])
    for offered in (7, 3, 1, 8):  # the last one is no word the sampler ever draws
        draft = _engine.CopyDraft([offered, 9], vocab)
        near, mass = draft.mass(4)
        decision, sound, *_ = sampler_law.accept(
            mx.repeat(mx.array([scores]), 3 * len(numbers), axis=0), many(draft.ids(2)[0]), many(near), many(mass), law, None,
            mx.array([[coin, 0.999] for coin, _ in numbers]), mx.array([[draw] for _, draw in numbers]),
        )
        assert all(sound.tolist())
        seen = collections.Counter(offered if kept else word for kept, word in zip(*decision.tolist()))
        shares = {word: count / len(numbers) for word, count in seen.items()}
        assert shares == pytest.approx(dict(zip(ids, odds)), abs=0.02)
