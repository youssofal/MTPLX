"""What reading a prompt costs beside the chat's own rows, as the kernels that read it on this Mac say.

The 35B has 16 query heads. The kernel that reads chosen blocks on an M1 to M4 takes 24, so there every piece of a prompt
meets the whole chat. 3.2.0 kept both tables and the mask of such a piece as wide as the chat: a 48 GB M4 Pro admitted
136,469 tokens, ran out of memory halfway and answered 507, every retry the same.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mtplx import generation, nax_detect
from mtplx.kernels import launch_cuts, prefill_dense_rows, prompt_attention, prompt_seen, qsa_nax_half2, qsa_prefill_direct, qsa_prefill_flash
from mtplx.models import qwen4_exp
from mtplx.server import openai as server

GIB = 1 << 30
SHAPE = {"heads": 16, "kv_heads": 2, "head_dim": 256}
WIDE = {"MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT": "4096"}  # what a Mac with tensor units is given


def _pack(heads: int):
    """The 35B (16 heads) and Flash-Next (24), as far as the bill reads them."""

    layers = (["linear_attention"] * 3 + ["full_attention"]) * (10 if heads == 16 else 12)
    args = SimpleNamespace(
        layer_types=layers, num_attention_heads=heads, num_key_value_heads=2, head_dim=256, hidden_size=2560, hc_count=4,
        linear_num_key_heads=16, linear_key_head_dim=128, linear_num_value_heads=48, linear_value_head_dim=128,
        ple_layer_ids=[2], indexer_n_heads=4, indexer_head_dim=128, indexer_compress_ratio=4,
    )  # fmt: skip
    return SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(args=args)), mtp_enabled=True)


@pytest.fixture
def mac(monkeypatch):
    """This process reads as the Mac named: which kernels there are is played, what they take is their own answer."""

    for name in ("MTPLX_QWEN4_PREFILL_WIDE_BILL", "MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL", "MTPLX_QSA_PREFILL_MIN_CONTEXT", "MTPLX_QSA_PREFILL_FLASH_MIN_CONTEXT",
                 "MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT", "MTPLX_QSA_PREFILL_GATHER", "MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE", *WIDE):  # fmt: skip
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(prefill_dense_rows, "memory_left", lambda: 20 * GIB)
    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    monkeypatch.setattr(qwen4_exp, "_qsa_prefill_enabled", lambda: True)

    def play(chip: str):
        m5 = chip == "M5"
        monkeypatch.setattr(nax_detect, "nax_available", lambda: m5)
        monkeypatch.setattr(qsa_nax_half2, "qsa_nax_half2_supported", lambda *a, **k: m5)
        monkeypatch.setattr(qsa_prefill_flash, "qsa_prefill_flash_supported", lambda *a, **k: m5)
        monkeypatch.setattr(qsa_prefill_direct, "_lane_unavailable_reason", lambda: "tensor units serve" if m5 else None)
        monkeypatch.setattr(qsa_prefill_direct, "_on_metal_device", lambda: True)
        monkeypatch.setattr(prompt_attention, "_PROVEN", {})
        monkeypatch.setattr(prompt_seen, "_PROVEN", {(8, generation.mx.bfloat16): True, (12, generation.mx.bfloat16): True} if m5 else {})
        for name, value in WIDE.items():
            monkeypatch.setenv(name, value if m5 else "0")

    return play


def _bill(heads: int, tokens: int, *, rows: int = 2048, start: int = 0):
    return generation._qwen4_wide_prefill_need(_pack(heads), rows=rows, prompt_tokens=tokens, per_token=24_576, start=start)


def test_who_reads_a_piece_through_its_chosen_blocks(mac):
    crossover = lambda heads, rows: qwen4_exp.prompt_piece_crossover(rows, heads=heads, kv_heads=2, head_dim=256)  # noqa: E731
    mac("M5")
    assert [crossover(16, 2048), crossover(16, 2047), crossover(24, 4096)] == [4096, 32_768, 4096]
    mac("M4")
    assert [crossover(24, 2048), crossover(24, 300)] == [32_768, 32_768]
    assert crossover(16, 2048) is None, "the kernel of an M1 to M4 takes 24 heads: every piece of the 35B meets the whole chat"


def test_on_an_older_mac_a_long_chat_costs_the_35b_no_more_to_read_than_a_short_one(mac):
    mac("M4")
    beside = {}
    for tokens in (45_056, 88_560, 136_469, 208_896, 360_448):
        bill = _bill(16, tokens)
        assert bill["dense_attention_keys"] == tokens
        assert generation._qwen4_dense_moments(2048, tokens, SHAPE)[tokens] <= prefill_dense_rows.AUTO_TABLE_BYTES
        beside[tokens] = bill["transient_bytes"]
    assert {beside.pop(tokens) for tokens in (88_560, 136_469, 208_896, 360_448)} == {2 * GIB}
    assert beside.pop(45_056) < 2.2 * GIB  # choosing the blocks takes its most at 34,816, a little before that length
    mac("M5")  # one forward of 2,048 rows and the fixed part: the same
    assert _bill(16, 136_469)["transient_bytes"] == 2 * GIB


def test_flash_next_reads_the_same_way_up_to_its_sparse_kernel(mac):
    mac("M4")
    short, longer = _bill(24, 30_000), _bill(24, 200_000)
    assert short["dense_attention_keys"] == 30_000 and longer["dense_attention_keys"] == 32_768
    tables = longer["dense_attention_bytes"] - 7 * 2048 * 32_768  # what choosing the blocks takes there
    assert tables <= prefill_dense_rows.AUTO_TABLE_BYTES, "3.2.0 held 6.3 GiB here"


@pytest.mark.parametrize("tokens, keys", [(34_816, 0), (33_500, 0), (32_700, 32_699), (42_940, 0)])
def test_a_last_piece_that_begins_past_the_crossover_needs_no_table(mac, tokens, keys):
    """34,816 tokens on a 36 GB M5: the last piece has 2,047 rows and begins at 32,768, where the sparse kernel takes it. It
    was charged 2.8 GB of tables over the whole prompt, and the prompt was refused."""

    mac("M5")
    last = server._prefill_last_chunk_rows(tokens, 2048)
    bill = _bill(16, tokens, rows=last, start=tokens - 1 - last)
    assert bill["dense_attention_keys"] == min(keys + 1, tokens) if keys else bill["dense_attention_bytes"] == 0
    assert bill["need_bytes"] <= _bill(16, tokens)["need_bytes"] + GIB


def test_a_short_piece_of_a_chat_on_an_m5_is_charged_what_its_rows_see(mac):
    mac("M5")
    bill = _bill(16, 20_000, rows=600, start=19_399)
    assert bill["dense_attention_bytes"] == 600 * (4 * 16 * 4 * 520 + 7 * 20_000)


def test_an_only_piece_is_priced_at_its_own_rows():
    assert [server._prefill_last_chunk_rows(new, 2048) for new in (1, 2, 2000, 2048, 2049, 4097, 34_816)] == [0, 1, 1999, 2047, 0, 0, 2047]
    assert server._prefill_last_chunk_rows(34_816, None) == 0


def test_where_the_library_reads_it_is_one_table_as_wide_as_the_chat(mac, monkeypatch):
    mac("M4")
    monkeypatch.setattr(prompt_attention, "_PROVEN", {(8, generation.mx.bfloat16, 4): 0})  # its bits were not the library's here
    one = qwen4_exp._dense_row_bytes(16, 2, 100_000, 513, generation.mx.bfloat16)
    assert one == 16 * 2 * 100_000


@pytest.mark.parametrize("tokens, table", [(262_139, 16_416), (262_144, 32_832), (360_448, 32_832), (524_279, 32_832), (524_280, None), (774_144, None)])
def test_the_bill_ends_where_the_kernel_of_an_older_mac_ends(mac, tokens, table):
    """A block's number has 16 bits. The bill went on with narrow tables where the library read already: 0.5 GiB for 2.7."""

    mac("M4")
    mx = generation.mx
    q, k = (mx.zeros((1, heads, length, 256), mx.bfloat16) for heads, length in ((16, 2048), (2, tokens)))
    assert prompt_attention.fits(q, k, k, mx.zeros((1, 1, 2048, tokens), mx.bool_)) is (table is not None)
    one = qwen4_exp._dense_row_bytes(16, 2, tokens, 513, mx.bfloat16)
    assert one == (2 * 2 * 16 * table + 3 * tokens if table else 2 * 16 * tokens)
    whole = qwen4_exp.prompt_piece_bytes(2048, tokens, heads=16, kv_heads=2)
    assert whole == one * prefill_dense_rows.billed_rows(2048, one) and (table is None or whole <= prefill_dense_rows.AUTO_TABLE_BYTES)
