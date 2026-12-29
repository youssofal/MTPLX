"""A request that fits nowhere runs a wider chunk when it costs the same.

Flash-Next's prefill ladder is 4,096 rows, then 2,048. When neither width
clears the shed lines, the admission reclaims what it can and runs the
request at its cheapest width. On the 128 GB Mac that was 2,048 rows even
where the wider chunk cost the request nothing more:

* his 2026-11-12 Pi session, rows 701 and 703: a 2,105-token screenshot turn
  at 148K and 151K, 2.48 GB of growth at 4,096 rows against 2.45 at 2,048
  (one forward of 2,105 rows, or two of 2,048 and 56). Two forwards read the
  experts twice: 0.3 to 0.5 s more prefill on those turns;
* window n4a2: a 193,533-token cold prompt whose peak is the start of its
  answer (12.66 GB at either width) read all of its prompt at 2,048 rows.

The wider chunk runs only when its growth is within the narrow rungs'
tolerance of the least, it never turns an admitted request into a refused
one, and its forwards fit as any admitted prefill's do (each reserves at
most the tolerance more, or the prefill alone clears the shed lines), so the
per-chunk check keeps its headroom. Reclamation still prices the narrow
width: nobody's state is taken for the wider one.

Machine and bills are mocked as in test_memguard_admission (no model, no GPU).
"""

from __future__ import annotations

import pytest

import mtplx.server.openai as srv
from test_memguard_admission import (  # noqa: F401  (_served_profile: autouse)
    GIB,
    _flash_next_state,
    _install,
    _Machine,
    _manager,
    _served_profile,
)

TOL = srv._NARROW_CHUNK_MIN_SAVING_BYTES
MIB = 1024**2


def _sparse_bill(state, *, rows, prompt_tokens, geometry, start=0):
    """The itemized bill of a sparse Flash-Next forward: 512 KiB a row of
    forward intermediates plus a fixed GiB (generation._qwen4_wide_prefill_need
    past the crossover, mid-loop evals on)."""

    return 512 * 1024 * int(rows) + GIB, "qsa_itemized"


def _admit(monkeypatch, *, prompt_tokens, base_gib, snapshot_with_bank=False, bill=_sparse_bill):
    monkeypatch.setattr(srv, "_admission_scratch_bytes", bill)
    manager = _manager()
    state = _flash_next_state(manager, limit_gib=96)
    if snapshot_with_bank:
        # The backend clones the prompt cache before decode when it banks the
        # turn: the request's peak is the start of its answer.
        state.runtime.keeps_prompt_snapshot_with_bank = True
    machine = _Machine(manager.bank, base_gib=base_gib, cache_gib=0.0, host_gib=0.0)
    _install(monkeypatch, machine)
    monkeypatch.setattr(srv, "_read_system_memory", lambda: None)  # the engine line decides
    return srv._prefill_admission_shed(
        state,
        prompt_ids=list(range(prompt_tokens)),
        session_bank=manager.bank,
        session_id="anon-same-cost",
        prefill_chunk_tokens=4096,
        restore_mode="clone",
    )


def _threshold() -> int:
    return int(96 * GIB * srv._PREFILL_ADMISSION_PRESSURE_FRACTION)


def _base_for(projected_bytes: int, growth: int) -> float:
    return (projected_bytes - growth) / GIB


class TestScreenshotTurnShape:
    """2,105 new tokens: one forward of 2,105 rows against two of 2,048 and 56."""

    PROMPT = 2_105

    def _priced(self, monkeypatch, base_gib):
        return _admit(monkeypatch, prompt_tokens=self.PROMPT, base_gib=base_gib)

    def test_it_runs_the_wider_chunk_when_both_are_over_the_line(self, monkeypatch):
        probe = self._priced(monkeypatch, base_gib=95.0)  # prices both widths
        wide = probe["growth_by_chunk"]["4096"]
        narrow = probe["growth_by_chunk"]["2048"]
        assert 0 < wide - narrow <= TOL  # 57 rows of forward: about 30 MB
        # Over the shed line at both widths, under the limit at both.
        base = _base_for(_threshold() + 64 * MIB, narrow)
        receipt = self._priced(monkeypatch, base_gib=base)
        assert receipt.get("refused") is not True
        assert receipt["prefill_chunk_tokens"] == 4096
        same = receipt["same_cost_wider_chunk"]
        assert same["instead_of"] == 2048
        assert same["growth_bytes"] - same["instead_growth_bytes"] == wide - narrow
        assert same["chunk_bytes"] - same["instead_chunk_bytes"] <= TOL

    def test_the_wider_chunk_never_makes_an_admitted_request_refused(self, monkeypatch):
        probe = self._priced(monkeypatch, base_gib=95.0)
        wide = probe["growth_by_chunk"]["4096"]
        narrow = probe["growth_by_chunk"]["2048"]
        limit = 96 * GIB
        # Under the limit at 2,048 rows, over it at 4,096.
        base = _base_for(limit - (wide - narrow) // 2, narrow)
        receipt = self._priced(monkeypatch, base_gib=base)
        assert receipt.get("refused") is not True
        assert receipt["prefill_chunk_tokens"] == 2048
        assert "same_cost_wider_chunk" not in receipt


class TestAnswerStartPeak:
    """A long cold prompt whose peak is the copy banked before its answer:
    the same growth at either width."""

    PROMPT = 160_000

    def _priced(self, monkeypatch, base_gib):
        return _admit(
            monkeypatch, prompt_tokens=self.PROMPT, base_gib=base_gib, snapshot_with_bank=True
        )

    def _probe(self, monkeypatch):
        probe = self._priced(monkeypatch, base_gib=95.0)
        assert probe is not None
        growth = probe["growth_by_chunk"]
        assert growth["4096"] == growth["2048"]
        assert probe["growth"]["decode_start_bytes"] == growth["2048"]
        return growth["2048"]

    def test_it_reads_the_prompt_at_the_wider_chunk(self, monkeypatch):
        growth = self._probe(monkeypatch)
        base = _base_for(_threshold() + 256 * MIB, growth)
        receipt = self._priced(monkeypatch, base_gib=base)
        assert receipt.get("refused") is not True
        assert receipt["prefill_chunk_tokens"] == 4096
        assert receipt["same_cost_wider_chunk"]["instead_of"] == 2048
        # Its forwards fit as an admitted prefill's: the prefill alone clears
        # the shed line, so the per-chunk check keeps that headroom.
        assert receipt["growth"]["prefill_end_bytes"] + int(base * GIB) <= _threshold()

    def test_not_when_its_prefill_alone_is_over_the_line(self, monkeypatch):
        """The same growth, but the wider prefill itself would leave the
        per-chunk check less room than any admitted prefill gets: the
        narrower chunk stays."""

        growth = self._probe(monkeypatch)
        probe = self._priced(monkeypatch, base_gib=95.0)
        # The 4,096-row prefill end: the 2,048-row one plus a GiB of forward
        # (2,048 more rows at 512 KiB) plus 2,048 rows of KV.
        narrow_prefill = probe["growth"]["prefill_end_bytes"]
        assert probe["growth"]["prefill_chunk_tokens"] == 2048
        wide_prefill = narrow_prefill + 2048 * 512 * 1024
        base = _base_for(_threshold() + 64 * MIB, wide_prefill)
        assert int(base * GIB) + growth <= 96 * GIB  # admitted at either width
        receipt = self._priced(monkeypatch, base_gib=base)
        assert receipt.get("refused") is not True
        assert receipt["prefill_chunk_tokens"] == 2048
        assert "same_cost_wider_chunk" not in receipt


def test_a_request_that_fits_keeps_the_widest_chunk(monkeypatch):
    receipt = _admit(monkeypatch, prompt_tokens=2_105, base_gib=1.0)
    assert receipt is None


def test_when_the_narrow_chunk_saves_memory_it_still_runs_narrow(monkeypatch):
    """A cold 40K prompt: the wider forward's bill is a GiB more, and the
    peak is the prefill's, so narrowing is a real saving."""

    probe = _admit(monkeypatch, prompt_tokens=40_000, base_gib=95.0)
    wide = probe["growth_by_chunk"]["4096"]
    narrow = probe["growth_by_chunk"]["2048"]
    assert wide - narrow > TOL
    base = _base_for(_threshold() + 64 * MIB, narrow)
    receipt = _admit(monkeypatch, prompt_tokens=40_000, base_gib=base)
    assert receipt["prefill_chunk_tokens"] == 2048
    assert "same_cost_wider_chunk" not in receipt
