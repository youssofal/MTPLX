# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The lookup chain's prompt index, built in one pass, proposes what the table filled token by token did."""

import random

from mtplx import draft_lookup_chain as chain


def _filled_token_by_token(prompt, max_positions=chain.DEFAULT_MAX_POSITIONS_PER_KEY):
    table, window = chain._BoundedHashTable(1 << 20, max_positions), chain.Rolling4GramWindow()
    for at, token in enumerate(prompt):
        if (key := window.push(token)) is not None:
            table.add(key, at + 1)
    return table


def _text(rng, size, lines=300):
    pool = [[rng.randrange(150_000) for _ in range(rng.randrange(1, 15))] for _ in range(lines)]
    out = []
    while len(out) < size:
        out += pool[int(rng.random() ** 3 * lines)]
    return out[:size]


def test_every_place_and_every_proposal_is_the_same():
    rng = random.Random(9)
    for size in (0, 1, 3, 4, 5, 400, 9_000):
        prompt = _text(rng, size)
        slot = chain.LookupChainSlot(max_draft_len=16)
        assert slot.seed_prompt(prompt) == size
        old = _filled_token_by_token(prompt)
        assert len(slot._prompt_table) == len(old) and list(old._buckets) != [0]
        for key, places in old._buckets.items():
            assert slot._prompt_table.get(key) == places
        assert slot._prompt_table.get(12345) is None
        other = chain.LookupChainSlot(max_draft_len=16)
        other.seed_prompt(prompt)
        other._prompt_table = old
        answer = _text(rng, 60) + prompt[size // 2 : size // 2 + 60]
        for at in range(0, len(answer), 3):
            slot.append_committed(answer[at : at + 3]), other.append_committed(answer[at : at + 3])
            assert slot.propose() == other.propose()


def test_a_long_prompt_keeps_its_first_passages():
    rng = random.Random(4)
    prompt = [rng.randrange(150_000) for _ in range(90_000)]
    slot = chain.LookupChainSlot(max_draft_len=8)
    slot.seed_prompt(prompt)
    slot.append_committed(prompt[100:110])
    assert slot.propose().tokens == tuple(prompt[110:118])
