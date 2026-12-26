# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The copy lane's own tests, tested: a lane that keeps every rule passes them, and each planted fault is caught.

A check that no fault can fail says nothing about the engine. Every fault here has happened before, in this engine or in
another one.
"""

import pytest

from tests import test_copy_lane_chats as chats
from tests import test_copy_lane_price as price
from tests import test_copy_lane_words as words
from tests.copy_lane_world import StandIn

#: The stand-in is plain Python: it is held to the rules at sizes and times it can reach.
SMALL = {
    "check_a_round_costs_microseconds_however_long_the_chat": dict(limit_us=400.0, sizes=(2_000, 24_000)),
    "check_a_hostile_chat_does_not_stop_the_world": dict(limit_us=9_000.0, size=12_000),
    "check_an_old_passage_is_found": dict(size=24_000),
    "check_a_next_turn_costs_only_its_new_words": dict(size=24_000),
    "check_new_text_is_not_slower": dict(most=0.02),  # its faulty versions lose 2.5% and more
}
#: Each fault and a check that has to see it.
FAULTS = [
    ("a hash is taken for a match", price.check_found_again_after_every_small_change),
    ("a short passage is filled with zeros", words.check_a_draft_is_what_the_chat_says),
    ("a slow price is never looked at again", price.check_a_busy_mac_does_not_end_copying),
    ("a slow price is never looked at again", price.check_a_slow_answer_does_not_slow_the_next_ones),
    ("a width nobody compiled", words.check_a_round_has_a_compiled_size_and_fits),
    ("compared with the average round", price.check_rows_with_new_values_are_not_slower),
    ("control words are copied", words.check_control_words_end_a_passage),
    ("copies from the chat only", price.check_code_repeated_in_one_answer_is_copied_too),
    ("copies whatever it costs", price.check_new_text_is_not_slower),
    ("every place is compared", chats.check_a_hostile_chat_does_not_stop_the_world),
    ("more rows than there is room for", words.check_a_round_has_a_compiled_size_and_fits),
    ("one bad block ends copying", price.check_a_bad_stretch_does_not_end_copying),
    ("one slow round sets the price", price.check_a_clock_gone_mad),
    ("only the newest words are filed", chats.check_an_old_passage_is_found),
    ("read keeps the words of another branch", words.check_words_of_another_chat_never_come),
    ("steady looks at the clock", words.check_the_same_words_get_the_same_choice),
    ("the same dud again and again", words.check_a_dud_does_not_come_back),
    ("the word list is copied every round", chats.check_a_round_costs_microseconds_however_long_the_chat),
    ("words taken back stay filed", words.check_words_taken_back_are_gone),
]


def _run(check, make) -> None:
    check(make, **SMALL.get(check.__name__, {}))


def _with(fault: str):
    kind = type("Faulty", (StandIn,), {"fault": fault})
    return lambda *args, **more: kind(*args, **more)


@pytest.mark.parametrize("check", [*words.CHECKS, *price.CHECKS, *chats.CHECKS], ids=lambda check: check.__name__[6:])
def test_a_lane_that_keeps_the_rules_passes(check):
    _run(check, StandIn)


@pytest.mark.parametrize("fault, check", FAULTS, ids=[f"{fault}, {check.__name__[6:]}" for fault, check in FAULTS])
def test_a_planted_fault_is_seen(fault, check):
    with pytest.raises((AssertionError, ArithmeticError, LookupError, ValueError)):
        _run(check, _with(fault))
