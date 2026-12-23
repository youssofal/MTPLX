"""A spilled session is restored whole from SSD, not from a neighbour's head.

Measured on 2026-10-09 (Qwen3.8-27B, 7 GB bank, two conversations sharing a
4,019-token system prompt): after the bank spilled conversation A to SSD to
make room for B, A's next turn found no exact prefix in RAM and took the
near-prefix lane first. That lane asked the SSD tier for its best candidate,
which was A's own spilled entry, a whole prefix of the prompt; it hydrated
it (5.4 GB), refused it (the lane serves only matched < prefix_len; whole
prefixes are the exact lane's), and served B's checkpoint at the shared
system prompt instead. The turn restored 4,019 tokens and re-read 54,510
(143 s), while session_bank.restore() would have read A's 57,989 tokens back
from SSD. The near lane now has to beat the longest SSD whole prefix, read
from the manifest without hydrating anything.

CPU-sized: toy runtime, real SessionBank and cold tier on tmp_path.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx

from mtplx.cache_bank import SessionBankColdTier
from mtplx.cache_state import CacheSnapshot
from mtplx.generation import restore_or_prefill_prompt_state
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from mtplx.session_bank import SessionBank

MODEL = str(Path("models/example"))
SPILLED = list(range(1, 42))  # conversation A, on SSD only
PROMPT = tuple(SPILLED + [70, 71, 72])  # A's next turn
NEIGHBOUR = SPILLED[:16] + [90 + i for i in range(30)]  # B shares 16 tokens


def _runtime() -> SimpleNamespace:
    return SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)


def _tier(tmp_path) -> SessionBankColdTier:
    return SessionBankColdTier(
        base_dir=tmp_path / "session-bank", mode="on", min_prefix_tokens=2
    )


def _bank(cold) -> SessionBank:
    return SessionBank(
        max_entries=8, max_bytes=4096, per_session_max_bytes=4096, cold_tier=cold
    )


def _put(bank: SessionBank, token_ids, session_id: str):
    return bank.put_snapshot(
        runtime=_runtime(),
        token_ids=token_ids,
        cache_snapshot=CacheSnapshot(states=(), meta_states=()),
        logits=None,
        hidden=None,
        session_id=session_id,
        snapshot_epoch=len(token_ids),
        nbytes_override=128,
    )


def _spill_a_keep_b(tmp_path):
    cold = _tier(tmp_path)
    bank = _bank(cold)
    _put(bank, SPILLED, "a")
    assert cold.flush(timeout_s=5.0) is True
    bank.clear()
    _put(bank, NEIGHBOUR, "b")
    return cold, bank


def _count_hydrations(cold, monkeypatch) -> list:
    calls: list = []
    original = cold._restore_row

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(cold, "_restore_row", spy)
    return calls


def test_the_probe_reads_the_manifest_only(tmp_path, monkeypatch):
    cold, bank = _spill_a_keep_b(tmp_path)
    try:
        calls = _count_hydrations(cold, monkeypatch)
        before = cold.stats()
        probe = {"model_path": MODEL, "mtp_enabled": True}
        assert bank.cold_exact_prefix_len(PROMPT, **probe) == len(SPILLED)
        # A prompt that shares only the opening: no whole prefix on SSD. (Not
        # B's own: the writer may have saved B by now.)
        assert bank.cold_exact_prefix_len((*SPILLED[:16], *range(200, 230)), **probe) == 0
        # Another identity never matches.
        assert bank.cold_exact_prefix_len(PROMPT, model_path="other", mtp_enabled=True) == 0
        assert calls == []
        after = cold.stats()
        for key in ("restore_hits", "restore_misses", "restore_failures"):
            assert after[key] == before[key]
    finally:
        cold.close()


def test_the_probe_is_zero_without_a_readable_tier(tmp_path):
    assert SessionBank(max_entries=2, max_bytes=4096).cold_exact_prefix_len(
        PROMPT, model_path=MODEL, mtp_enabled=True
    ) == 0
    cold = SessionBankColdTier(
        base_dir=tmp_path / "write-only", mode="write-only", min_prefix_tokens=2
    )
    try:
        assert cold.exact_prefix_len(PROMPT, model_path=MODEL, mtp_enabled=True) == 0
    finally:
        cold.close()


def _near(bank: SessionBank, floor: int):
    return bank.near_prefix_candidates(
        PROMPT,
        min_matched_tokens=4,
        block_size=8,
        block_min_matched_tokens=8,
        model_path=MODEL,
        mtp_enabled=True,
        min_restore_tokens=floor,
    )


def test_without_the_floor_the_spilled_session_is_hydrated_for_nothing(
    tmp_path, monkeypatch
):
    """The 2026-10-09 shape: the best candidate is A's whole prefix (which the
    near lane refuses), hydrated on the request path."""
    cold, bank = _spill_a_keep_b(tmp_path)
    try:
        calls = _count_hydrations(cold, monkeypatch)
        matches = _near(bank, 0)
        assert calls == [1]
        entry, matched = matches[0]
        assert getattr(entry, "cache_source", None) == "ssd"
        assert matched == entry.prefix_len == len(SPILLED)
    finally:
        cold.close()


def test_at_the_floor_nothing_is_hydrated_and_no_candidate_beats_it(
    tmp_path, monkeypatch
):
    cold, bank = _spill_a_keep_b(tmp_path)
    try:
        calls = _count_hydrations(cold, monkeypatch)
        floor = bank.cold_exact_prefix_len(PROMPT, model_path=MODEL, mtp_enabled=True)
        matches = _near(bank, floor)
        assert calls == []
        assert all(int(matched) <= floor for _entry, matched in matches)
    finally:
        cold.close()


# ---- restore_or_prefill_prompt_state hands the turn to the exact lane ----


class _TinyModel:
    def make_cache(self):
        return []

    def make_mtp_cache(self):
        return []

    def __call__(self, input_ids, *, cache=None, return_hidden=False,
                 hidden_variant=None, emit_logits=True, logits_keep=None):
        length = int(input_ids.shape[1])
        hidden = mx.zeros((1, length, 2), dtype=mx.float32)
        keep = length if logits_keep is None else min(length, max(1, int(logits_keep)))
        logits = mx.zeros((1, keep, 4), dtype=mx.float32)
        if not emit_logits:
            return (None, hidden) if return_hidden else None
        return (logits, hidden) if return_hidden else logits


def _tiny_runtime() -> MTPLXRuntime:
    return MTPLXRuntime(
        model=_TinyModel(),
        tokenizer=SimpleNamespace(decode=lambda tokens, **_: ""),
        model_path=Path("tiny"),
        mtp_enabled=True,
        contract=MTPContract(),
    )


class _SpilledBank:
    """RAM holds no exact prefix (``ram_exact`` 0) or a short one; SSD holds
    ``ssd_exact`` tokens, served by restore() as an SSD clone."""

    SUPPORTS_NEAR_PREFIX_MIN_RESTORE = True
    last_miss_reason = None
    cold_tier = None
    eviction_log = ()

    def __init__(self, *, ram_exact: int, ssd_exact: int):
        self.ram_exact = ram_exact
        self.ssd_exact = ssd_exact
        self.near_floors: list[int] = []
        self.probes = 0

    def longest_prefix(self, _ids):
        return SimpleNamespace(prefix_len=self.ram_exact) if self.ram_exact else None

    def cold_exact_prefix_len(self, _ids, **_kwargs):
        self.probes += 1
        return self.ssd_exact

    def near_prefix_candidates(self, _ids, **kwargs):
        self.near_floors.append(int(kwargs["min_restore_tokens"]))
        return []

    def restore(self, rt, ids, **kwargs):
        factory = kwargs.get("cache_factory")
        prefix_len = (
            self.ssd_exact
            if self.ssd_exact > self.ram_exact
            else self.ram_exact
        )
        from_ssd = self.ssd_exact > self.ram_exact
        return SimpleNamespace(
            entry=SimpleNamespace(
                prefix_len=prefix_len,
                token_ids=tuple(ids[:prefix_len]),
            ),
            cache=factory() if callable(factory) else rt.make_cache(),
            logits=mx.zeros((1, 4), dtype=mx.float32),
            hidden=mx.zeros((1, 1, 2), dtype=mx.float32),
            mtp_history_cache=[],
            restore_mode="ssd_clone" if from_ssd else "clone",
            cache_source="ssd" if from_ssd else "ram",
            ssd_cache_hit=from_ssd,
            ssd_cached_tokens=prefix_len if from_ssd else 0,
            ssd_restore_s=0.25 if from_ssd else 0.0,
        )

    def held_by_session(self):
        return []

    def longest_shared_prefix_tokens(self, _ids, *, session_id=None):
        return self.ssd_exact


def test_the_near_lane_must_beat_the_spilled_whole_prefix():
    bank = _SpilledBank(ram_exact=0, ssd_exact=41)
    state = restore_or_prefill_prompt_state(
        _tiny_runtime(), list(PROMPT), session_bank=bank, session_id="a"
    )
    assert bank.near_floors == [41]
    assert state.ssd_cache_hit is True
    assert state.cached_tokens == 41
    assert state.suffix_tokens == len(PROMPT) - 41


def test_a_ram_exact_prefix_keeps_its_own_floor_and_skips_the_probe():
    # Shorter RAM (< prompt) probes SSD so a strictly longer spilled prefix wins.
    bank_ssd_longer = _SpilledBank(ram_exact=30, ssd_exact=41)
    restore_or_prefill_prompt_state(
        _tiny_runtime(), list(PROMPT), session_bank=bank_ssd_longer, session_id="a"
    )
    assert bank_ssd_longer.probes == 1
    assert bank_ssd_longer.near_floors == [41]

    # When SSD is shorter than RAM, RAM keeps its own floor.
    bank_ram_longer = _SpilledBank(ram_exact=30, ssd_exact=20)
    restore_or_prefill_prompt_state(
        _tiny_runtime(), list(PROMPT), session_bank=bank_ram_longer, session_id="a"
    )
    assert bank_ram_longer.probes == 1
    assert bank_ram_longer.near_floors == [30]

    # When RAM already matches the full prompt, SSD probing is skipped entirely.
    bank_ram_full = _SpilledBank(ram_exact=len(PROMPT), ssd_exact=41)
    restore_or_prefill_prompt_state(
        _tiny_runtime(), list(PROMPT), session_bank=bank_ram_full, session_id="a"
    )
    assert bank_ram_full.probes == 0


def test_the_probe_skips_a_row_the_exact_lane_refuses_for_its_missing_logits(tmp_path):
    """An MTP request names a hidden variant, and the exact lane refuses an
    SSD record without the entry's final logits and hidden
    (ssd_missing_mtp_generation_state): a lease returned at a boundary is
    written that way. Counted as the floor, such a row made the near lane
    stand aside for a restore that decoded the whole row and refused it."""
    variant = "post_norm"
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        bank.put_snapshot(
            runtime=_runtime(),
            token_ids=SPILLED,
            cache_snapshot=CacheSnapshot(states=(), meta_states=()),
            logits=None,
            hidden=None,
            hidden_variant=variant,
            session_id="a",
            snapshot_epoch=len(SPILLED),
            nbytes_override=128,
        )
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()
        # The exact lane refuses this record for this request ...
        assert bank.restore(_runtime(), PROMPT, hidden_variant=variant) is None
        assert bank.last_miss_reason == "ssd_missing_mtp_generation_state"
        # ... so it is no floor the near lane must beat.
        probe = {"model_path": MODEL, "mtp_enabled": True}
        assert bank.cold_exact_prefix_len(PROMPT, hidden_variant=variant, **probe) == 0
        # A request that names no hidden variant can be served from it.
        assert bank.cold_exact_prefix_len(PROMPT, **probe) == len(SPILLED)

        # The same conversation written with its final logits and hidden is
        # the floor again.
        bank.put_snapshot(
            runtime=_runtime(),
            token_ids=SPILLED + [70],
            cache_snapshot=CacheSnapshot(states=(), meta_states=()),
            logits=mx.zeros((1, 8)),
            hidden=mx.zeros((1, 1, 4)),
            hidden_variant=variant,
            session_id="a",
            snapshot_epoch=len(SPILLED) + 1,
            nbytes_override=128,
        )
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()
        assert bank.cold_exact_prefix_len(PROMPT, hidden_variant=variant, **probe) == len(SPILLED) + 1
    finally:
        cold.close()
