"""Rounds that check many copied words: what they leave in the draft head's rolling memory, and the limits elsewhere that
their number of rows must keep to. Where such a round may stop and what a break leaves in the chat's own memory is held by
`test_wide_copied_rounds.py`."""

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models import switch_layers

from mtplx import drafter_choice, generation, nax_detect
from mtplx.block_draft import serve_loop as loop
from mtplx.block_draft.runtime import FastBlockDrafterRuntime
from mtplx.copied_rounds import ladder
from mtplx.smode.profile import DEFAULT_KV_TAIL_TOKENS

from tests.test_block_draft_serve import TargetHead, _build_widened_qwen4_runtime, _make_drafter

#: The rows only a round of copied words has on the Qwen4 35B, with matrix units and before them.
MANY = {True: set(getattr(loop, "WIDE_ROUNDS", ())), False: set(getattr(loop, "WIDE_ROUNDS_PORTABLE", ()))}


@pytest.fixture(scope="module")
def reader(tmp_path_factory):
    rt = _build_widened_qwen4_runtime(tmp_path_factory.mktemp("wide"), seed=139)
    drafter = _make_drafter(
        "pairwise", seed=149, hidden_size=64, intermediate_size=128, head_dim=16, tap_layers=[0, 2], block_size=8, window=200, is_causal=True
    )
    return FastBlockDrafterRuntime(drafter, TargetHead(rt.model))


@pytest.mark.parametrize("before", [150, 199, 200, 1_000])
def test_a_long_copy_wraps_in_the_draft_heads_memory_as_single_words_do(reader, before):
    """That memory holds the last 200 words and begins again at its front. A round of 104 kept words crosses the end of it."""
    taps, rings = mx.random.normal((before + 104 + 7, 128), key=mx.random.key(before)), []
    for pieces in ((*[1] * before, 104, 7), (*[1] * (before + 111),)):
        ring, at = reader.new_ring(), 0
        for rows in pieces:
            reader.observe(ring, taps[at : at + rows], position=at)
            at += rows
        rings.append(ring)
    wide, single = rings
    assert (wide.start, wide.end) == (single.start, single.end) and wide.end == before + 111
    held = [place % cap for cap in wide.layer_capacities[:1] for place in range(wide.start, wide.end)]
    for one, other in zip((*wide.keys, *wide.values), (*single.keys, *single.values), strict=True):
        one, other = one[:, :, mx.array(held)], other[:, :, mx.array(held)]
        assert mx.abs(one - other).max().item() < 1e-3 * mx.abs(other).max().item()


def test_the_store_holds_every_round_the_idle_server_prepares():
    """A round pushed out of the store is recorded again while somebody waits. The Qwen4 35B has its ordinary sizes above
    temperature 0 and at it, and the wide ones above it only."""
    sized = getattr(drafter_choice, "sized_rows", lambda *_, **__: ())
    for units, many in MANY.items():
        greedy = set(drafter_choice.block_rows("qwen4_moe", tensor_units=units))
        assert len(greedy | set(sized("qwen4_moe", tensor_units=units))) + len(greedy) + len(many) <= loop._MAX_COMPILED_PROGRAMS


def _widest(tensor_units: bool) -> int:
    """The most rows a copied round of any model may have, on Macs with matrix units and before them."""
    families = ("dense", "routed", "nano", "gemma", "flash", "inkling", "inkling heads")
    rows = {rows for family in families for hidden in (2_048, 5_120) for rows in ladder(family, hidden=hidden, tensor_units=tensor_units)}
    return max(rows | MANY[tensor_units])


def test_a_slow_chip_never_checks_more_rows_than_it_reads_of_a_prompt_at_once():
    """macOS ends a GPU command that runs too long (#422). The longest chats are read 128 rows at a time on M1 and M2."""
    assert _widest(tensor_units=False) <= min(rows for _, rows in generation._M2_ULTRA_PREFILL_STEPS)


def test_the_8_bit_memory_keeps_more_words_in_full_than_a_broken_round_gives_back():
    """S mode on the older models: a break must not reach words that are already rounded to 8 bits."""
    assert _widest(tensor_units=True) <= DEFAULT_KV_TAIL_TOKENS


#: Experts a layer has and experts a word picks: the 3.6 35B, and small models where one expert is picked again and again.
EXPERTS = [(256, 8), (17, 8), (16, 8), (8, 8)]


@pytest.mark.parametrize("tensor_units", [False, True], ids=["before M5", "M5"])
@pytest.mark.parametrize("there, picked", EXPERTS)
def test_at_temperature_0_a_copied_round_keeps_the_expert_product_of_an_ordinary_one(tensor_units, there, picked):
    """From four picks an expert on the library multiplies them together and rounds otherwise. In a tiny model rounds of
    eight copied words changed greedy answers that way, rounds of four did not."""
    own = 4
    offered = ladder("routed", own, tensor_units=tensor_units, greedy=True, experts=(there, picked))
    assert [rows for rows in offered if rows > own and rows * picked >= 4 * there] == []


@pytest.mark.parametrize("there, picked", EXPERTS)
def test_at_temperature_0_every_row_of_a_copied_round_has_the_bits_of_a_row_alone(there, picked):
    """The library's own expert product at the widest round a greedy answer may copy in, in the 35B's number format."""
    if mx.default_device() != mx.gpu:
        pytest.skip("the library's expert product takes 16-bit numbers on the GPU only")
    rows = max(ladder("routed", 4, tensor_units=nax_detect.nax_available(), greedy=True, experts=(there, picked)))
    keys = mx.random.split(mx.random.key(5), 3)
    experts = switch_layers.SwitchGLU(128, 256, there)
    experts.set_dtype(mx.bfloat16)
    nn.quantize(experts, group_size=64, bits=4)
    words = mx.random.normal((1, rows, 128), key=keys[0]).astype(mx.bfloat16)
    picks = mx.argsort(mx.random.uniform(shape=(1, rows, there), key=keys[1]), axis=-1)[..., :picked].astype(mx.uint32)
    together = experts(words, picks)
    alone = mx.concatenate([experts(words[:, row : row + 1], picks[:, row : row + 1]) for row in range(rows)], axis=1)
    assert mx.array_equal(together, alone).item()


@pytest.mark.parametrize("family", ["nano", "inkling"])
def test_a_chat_that_copies_never_keeps_another_one_waiting_for_three_rounds(family):
    """These models write several chats in turns, a round each. In a group of the Qwen4 35B a copied word takes the place
    of a drafted one, and the round stays as wide as it was."""
    assert max(cost for units in (True, False) for cost in ladder(family, tensor_units=units).values()) < 3
