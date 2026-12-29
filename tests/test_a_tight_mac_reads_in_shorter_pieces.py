"""Qwen4-35B on a 36 GB Mac with other programs open: nobody is refused whom a smaller piece of the prompt would let in.

29 December 2026, as an M4 and an M5, 8 GB of other programs: a new prompt of 60,000 tokens was broken off after 10,000 to
14,000, and a screenshot in a chat of 20,000. The check before each piece reserved 2.05 GiB, a piece takes 1.1 to 1.7.
"""

import json
from types import SimpleNamespace

import pytest
from test_memguard_admission import GIB, _flash_next_runtime, _install, _Machine, _manager, _put, _served_profile, _state  # noqa: F401

import mtplx.server.openai as srv
from mtplx.server.prefill_safety import settle_wide_prefill_chunk
from scripts import pack_memory

POINT = 64_536_592  # one return point of the 35B
ROW = 27_456  # a token of its chats


def _mac(gib: int, *, bank=None):
    facts = json.loads(pack_memory.FACTS.read_text())
    pack = facts["packs"]["qwen4-35b-a3b-bare-speed"]
    config = facts["configs"][pack["config"]]
    args = SimpleNamespace(**(config.get("text_config") or config))  # a loaded 35B says what it is only here, not in a config
    runtime = SimpleNamespace(model=SimpleNamespace(args=args), mtp_enabled=True, one_copy_store=True, one_copy_anchor_nbytes=POINT)
    plan = pack_memory.plan_on(pack, config, gib)
    return _state(bank, plan=plan, runtime=runtime, limit_gib=plan.usable_bytes / GIB, total_gib=gib)


# Nano's own check may settle on 1,024 to save a little. It read in pieces of 2,048 all the same, and still does.
RUNTIMES = {
    "the 35B": _mac(36).runtime,
    "Nano": SimpleNamespace(backend_id="nemochonk", model=SimpleNamespace()),
    "Nano from the SSD": SimpleNamespace(backend_id="nemochonk", model=SimpleNamespace(expert_stream=object())),
}


def _bill(state, width):
    geometry = srv._admission_geometry(state, prefill_width=width)
    return srv._prefill_forward_bill(state, new_tokens=60_000, width=width, prompt_tokens=60_000, geometry=geometry)


@pytest.mark.parametrize("gib, stands", [(36, 7 * POINT), (48, 0)])
def test_a_piece_is_not_charged_the_return_points_that_stand_already(gib, stands):
    bill = _bill(_mac(gib), 2048)
    assert bill["scratch"] + 2048 * ROW - bill["chunk_bytes"] == stands


def test_flash_next_is_charged_as_before():
    state = _mac(36)
    state.runtime = SimpleNamespace(**vars(_flash_next_runtime()), one_copy_anchor_nbytes=115_642_384)
    state.runtime.model.args.model_type = "qwen4_exp_text"
    bill = _bill(state, 2048)
    assert bill["chunk_bytes"] == bill["scratch"] + 2048 * srv._admission_geometry(state, prefill_width=2048).live_bytes_per_token


def _ask(monkeypatch, room_gib, *, saved_tokens=0):
    """A new prompt of 60,000 tokens where the GPU has ``room_gib`` left beside the model, with a saved chat in it."""

    manager = _manager()
    state = _mac(36, bank=manager)
    if saved_tokens:
        _put(manager.bank, range(9_000_000, 9_000_000 + saved_tokens), session_id="other", row_bytes=ROW)
    limit = state.metal_memory_caps["memory_limit_bytes"] / GIB
    _install(monkeypatch, _Machine(manager.bank, base_gib=limit - room_gib, cache_gib=0.0, host_gib=0.0))
    pricing: dict = {}
    receipt = srv._prefill_admission_shed(
        state, prompt_ids=list(range(60_000)), session_bank=manager.bank, session_id="pi", vision_splice=None, max_new_tokens=48,
        pricing=pricing, wide_prefill_rungs=[4096],
    )  # fmt: skip
    return receipt or {}, pricing["growth"], manager.bank


def _needs(monkeypatch, width):
    receipt, _growth, _bank = _ask(monkeypatch, 0.5)
    return receipt["growth_by_chunk"][str(width)] / GIB


def test_shorter_pieces_come_before_a_refusal_and_after_the_saved_chats(monkeypatch):
    whole, half, quarter = (_needs(monkeypatch, width) for width in (2048, 1024, 512))
    assert whole > half + 0.3 and half > quarter
    for room, width in ((whole + 0.05, 2048), (whole - 0.05, 1024), (half - 0.02, 512)):
        receipt, growth, _bank = _ask(monkeypatch, room)
        assert not receipt.get("refused") and growth["prefill_chunk_tokens"] == width
        assert ("shorter_pieces" in receipt["reclamation_steps"]) is (width < 2048)
        # What the read is told: None means the profile's own 2,048.
        read = {name: settle_wide_prefill_chunk(rt, prompt_tokens=60_000, rungs=[4096], pricing={"growth": growth}) for name, rt in RUNTIMES.items()}
        assert read == {"the 35B": width if width < 2048 else None, "Nano": None, "Nano from the SSD": None}
    receipt, _growth, _bank = _ask(monkeypatch, quarter - 0.05)
    assert receipt["refused"] and set(receipt["growth_by_chunk"]) >= {"2048", "1024", "512"}
    # A saved chat makes room first: the prompt keeps its fastest piece.
    receipt, growth, bank = _ask(monkeypatch, whole + 0.05, saved_tokens=20_000)
    assert not receipt.get("refused") and growth["prefill_chunk_tokens"] == 2048
    assert bank.total_nbytes == 0
