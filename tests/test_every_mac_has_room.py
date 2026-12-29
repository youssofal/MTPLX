"""More memory never gives less room for a chat, and what we suggest first has the room we state for it.

3.2.0 began to count 2.4 GiB of the 35B's word table that stay in memory from 36 GB up. On a 36 GB Mac the pack we
suggest first then started with room for 4,096 tokens, and nothing was red: no test asked the engine's plan about the
packs we offer. This one asks it for every pack of the catalog on every size of Mac, for both kinds of chip, without
loading anything (``scripts/pack_memory.py``).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mtplx.model_catalog import LEGACY_TIER, MODERN_TIER, recommended_models
from scripts.pack_memory import MACS, rooms

ROOT = Path(__file__).resolve().parents[1]
# The longest chat with the first pick, in tokens. From 96 GB on it is the 35B's whole window.
FIRST_PICK = {8: 32_768, 16: 20_480, 18: 45_056, 24: 28_672, 32: 143_360, 36: 65_536, 48: 303_104, 64: 679_936}
# Terms of the server's plan that say nothing about a Mac nobody has configured, in Default mode with our own packs.
NOT_ASKED = {
    "ngram_table_streamed_bytes",  # a note for the log
    "kv_quantization", "compute_mode", "kv_mode",  # as the plan assumes them
    "memory_budget_bytes", "usable_bytes_override", "usable_bytes_explicit", "headless_max", "explicit_limit_bytes",
    "prefill_transient_bytes_per_token",  # the dense way of reading, which no supported Mac takes
    "block_drafter_ring_bytes_per_token", "block_drafter_ring_fixed_bytes", "block_drafter_tap_transient_bytes",  # Nano's, off
}


@pytest.fixture(scope="module")
def room() -> dict[str, dict[int, int]]:
    return rooms()


def test_more_memory_never_gives_less_room(room):
    for pack, tokens in room.items():
        assert [tokens[gib] for gib in MACS] == sorted(tokens.values()), pack


@pytest.mark.parametrize("tier", (MODERN_TIER, LEGACY_TIER))
def test_the_first_pick_has_the_room_we_state(room, tier):
    for gib in MACS:
        first = recommended_models(memory_gib=gib, chip_tier=tier)[0]
        assert room[first.id][gib] >= FIRST_PICK.get(gib, 1_048_576), (tier, gib, first.id)


def test_a_new_term_of_the_servers_plan_is_asked_here_too():
    """The 2.4 GiB came in as a new term that no list of ours knew. The next one has to be added to the script."""

    server = (ROOT / "mtplx/server/openai.py").read_text(encoding="utf-8")
    block = server.split("_plan_inputs: dict[str, Any] = {", 1)[1].split("_fit_plan = _plan_memory(**_plan_inputs)", 1)[0]
    terms = {*re.findall(r'_plan_inputs\["(\w+)"\] =', block), *re.findall(r'^ {12}"(\w+)": ', block, re.M)}
    assert len(terms) > 20
    asked = set(re.findall(r'"(\w+)"', (ROOT / "scripts/pack_memory.py").read_text(encoding="utf-8")))
    assert terms - asked - NOT_ASKED == set()
