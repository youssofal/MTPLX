"""Prompt and generated tokens read as one, without being joined."""

from __future__ import annotations

import random

import pytest

from mtplx.token_ids import JoinedTokens


def test_indexing_and_slicing_match_the_concatenated_list():
    rng = random.Random(7)
    head = [rng.randrange(1000) for _ in range(257)]
    tail = [rng.randrange(1000) for _ in range(19)]
    joined, plain = JoinedTokens(head, tail), head + tail
    assert len(joined) == len(plain)
    for index in (*range(-len(plain), len(plain)),):
        assert joined[index] == plain[index]
    for piece in (slice(-6, None), slice(250, 262), slice(None, 5), slice(0, None, 37), slice(270, 400)):
        assert joined[piece] == plain[piece]
    with pytest.raises(IndexError):
        joined[len(plain)]
    with pytest.raises(IndexError):
        joined[-len(plain) - 1]


def test_the_view_tracks_tokens_appended_after_it_was_built():
    head, tail = [1, 2, 3], [4]
    joined = JoinedTokens(head, tail)
    tail.append(5)
    assert len(joined) == 5 and joined[-1] == 5
