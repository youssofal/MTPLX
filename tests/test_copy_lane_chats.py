# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Long chats, hostile chats, many agents: the copy lane's store of words costs microseconds a round and is there once.

Times are this thread's own processor time, so that a busy Mac does not fail them, and the limits are several times what
the lane needs.
"""

import ctypes
import gc
import random
import statistics
import threading
import time
from types import SimpleNamespace

import pytest

from tests.copy_lane_world import WIDTHS, StandIn, Vocabulary, engine_lane, play, source, words_of

CHEAP = {0: 100.0, 4: 100.0, 8: 101.0, 16: 102.0, 32: 104.0, 104: 110.0}
LONG = 250_000


def _long_chat(size: int, seed: int = 1) -> list[int]:
    """Real files one after another, again and again with other names, as tool results fill a chat."""
    words, rng = Vocabulary(), random.Random(seed)
    base = words("\n".join(source(name) for name in ("checkpoint_anchors.py", "one_copy.py", "README.md", "loop_guard.py")))
    chat: list[int] = []
    while len(chat) < size:
        at = rng.randrange(len(base) - 3_000)
        names = {word: 100_000 + rng.randrange(60_000) for word in rng.sample(base, 40)}
        chat += [names.get(word, word) for word in base[at : at + 3_000]]
    return chat[:size]


def _took(work) -> float:
    began = time.thread_time()
    work()
    return 1e6 * (time.thread_time() - began)


def _looks(lane, answer: list[int]) -> list[float]:
    """Microseconds of the lane in each round of an answer."""
    times, at = [], 1
    lane.wrote(answer[:1])
    while at < len(answer):
        began = time.thread_time()
        draft = lane.propose(104)
        block = words_of(draft)
        kept = next((k for k, word in enumerate(block) if answer[at + k : at + k + 1] != [word]), len(block))
        new = answer[at : at + kept + 1]
        lane.result(len(block) + 1, kept, 100.0) if block else lane.ordinary(len(new), 100.0)
        lane.wrote(new)
        times.append(1e6 * (time.thread_time() - began))
        at += len(new)
    return times


def check_a_round_costs_microseconds_however_long_the_chat(make, *, limit_us: float = 300.0, sizes=(2_000, LONG)) -> None:
    middle = {}
    for size in sizes:
        chat = _long_chat(size)
        lane = make(WIDTHS, CHEAP)
        lane.read(chat)
        rng, answer = random.Random(2), []
        for at in rng.sample(range(size - 200), 12):
            answer += chat[at : at + 90] + [rng.randrange(1, 900) for _ in range(12)]
        times = _looks(lane, answer)
        middle[size] = statistics.median(times)
        assert middle[size] < limit_us, (size, round(middle[size]), "microseconds in the middle")
        assert sorted(times)[int(0.98 * len(times))] < 20 * limit_us, (size, round(max(times)))
    assert middle[sizes[1]] < 12 * middle[sizes[0]] + 40, {size: round(us) for size, us in middle.items()}


HOSTILE = {
    "one word again and again": lambda n: [7] * n,
    "two words in turn": lambda n: [7, 8] * (n // 2),
    "a table of zeros": lambda n: ([11, 12, 13] * 40 + [9]) * (n // 121),
    "every word once": lambda n: list(range(1, n + 1)),
    "sixteen signs at random": lambda n: [random.Random(n + k // 4096).randrange(1, 17) for k in range(n)],
}


def check_a_hostile_chat_does_not_stop_the_world(make, *, limit_us: float = 5_000.0, size: int = LONG) -> None:
    """A picture's places, base64, a blank page, one minified line: every look finds a place, or thousands of them."""
    for name, build in HOSTILE.items():
        if name == "sixteen signs at random":
            rng = random.Random(5)
            chat = [rng.randrange(1, 17) for _ in range(size)]
        else:
            chat = build(size)
        lane = make(WIDTHS, CHEAP)
        began = _took(lambda: lane.read(chat))
        assert began < 4 * size + 200_000, (name, "reading", round(began / 1e3), "ms")
        answer = chat[: min(400, len(chat))] + [3, 5, 3, 5, 9]
        times = _looks(lane, answer)
        assert statistics.median(times) < limit_us and max(times) < 20 * limit_us, (name, round(statistics.median(times)), round(max(times)))


def check_an_old_passage_is_found(make, *, size: int = LONG) -> None:
    """The file was read at the very start of a chat of 250,000 words: it is still the one that is written back."""
    chat, rng, found = _long_chat(size), random.Random(3), 0
    marks = list(range(500_000, 500_000 + 64 * 40))
    places = [200 + k * (size - 1_000) // 63 for k in range(64)]
    for k, at in enumerate(places):
        chat[at : at + 40] = marks[40 * k : 40 * k + 40]
    lane = make(WIDTHS, CHEAP)
    lane.read(chat)
    for k in rng.sample(range(64), 64):
        quote = [1, 2, *marks[40 * k : 40 * k + 20]]
        for i in range(0, len(quote), 2):
            lane.ordinary(2, 100.0)
            lane.wrote(quote[i : i + 2])
        draft, rest = lane.propose(16), marks[40 * k + 20 : 40 * k + 40]
        found += words_of(draft)[:7] == rest[:7]
        lane.result(draft.rows, draft.rows - 1, 100.0) if draft is not None else lane.ordinary(2, 100.0)
        lane.wrote(rest)
    assert found >= 62, f"{found} of 64 old passages were found"


def check_a_next_turn_costs_only_its_new_words(make, *, size: int = LONG) -> None:
    chat = _long_chat(size + 2_000)
    lane = make(WIDTHS, CHEAP)
    whole = _took(lambda: lane.read(chat[:size]))
    turns = [_took(lambda end=end: lane.read(chat[:end])) for end in range(size + 400, size + 2_001, 400)]
    assert min(turns) < max(0.35 * whole, 5_000.0), (round(whole), [round(us) for us in turns], "microseconds")


def check_threads_do_not_disturb_each_other(make) -> None:
    """Requests that read one shared beginning while others write behind it: each gets what it gets alone."""
    common, faults = _long_chat(12_000), []

    def answer_of(k: int) -> list[int]:
        places = random.Random(k).sample(range(11_000), 10)
        return [word for at in places for word in (*common[at : at + 60], 900_000 + k)]

    def alone(k: int):
        lane = make(WIDTHS, CHEAP, steady=True)
        lane.read(common)
        return play(lane, answer_of(k), seed=k).drafts

    wanted = [alone(k) for k in range(8)]
    first = make(WIDTHS, CHEAP, steady=True)
    first.read(common)

    def work(k: int) -> None:
        try:
            for _ in range(3):
                if alone(k) != wanted[k]:
                    faults.append(k)
        except Exception as error:  # a thread's error must fail the test, not vanish
            faults.append((k, repr(error)))

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert not faults and not any(thread.is_alive() for thread in threads), faults


CHECKS = [value for name, value in sorted(globals().items()) if name.startswith("check_")]


@pytest.mark.parametrize("check", CHECKS, ids=lambda check: check.__name__[6:])
def test_the_engines_lane(check):
    check(engine_lane)


# ---------------------------------------------------------------------------------- only the engine's own: how much it holds


class _Zone(ctypes.Structure):
    _fields_ = [("blocks", ctypes.c_uint), ("used", ctypes.c_size_t), ("most", ctypes.c_size_t), ("taken", ctypes.c_size_t)]


def _heap() -> int:
    gc.collect()
    zone = _Zone()
    ctypes.CDLL("/usr/lib/libSystem.B.dylib").malloc_zone_statistics(None, ctypes.byref(zone))
    return zone.used


def test_eight_agents_hold_a_shared_chat_once_and_it_goes_with_them():
    """He does not want anything twice in memory. Eight agents over one chat hold little more than one, and when the last
    one is gone nothing stays."""
    chat = _long_chat(200_000)
    engine_lane()
    start = _heap()
    first = engine_lane(WIDTHS, CHEAP)
    first.read(chat)
    kept = first.chat()
    one = _heap() - start
    assert one < 24 * len(chat), f"{one / len(chat):.1f} bytes a word"
    lanes = []
    for k in range(8):
        lane = engine_lane(WIDTHS, CHEAP)
        lane.read(chat + [k + 1] * 50)
        lanes.append(lane)
    eight = _heap() - start
    assert eight < 1.5 * one + 400_000, f"one agent {one / 1e6:.1f} MB, eight {eight / 1e6:.1f} MB"
    del first, lanes, lane, kept
    assert _heap() - start < 0.05 * one + 200_000, "the words of chats that are gone are still in memory"


def test_the_stand_in_is_not_what_is_tested():
    assert not isinstance(engine_lane(), StandIn)
