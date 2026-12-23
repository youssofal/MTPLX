"""What a group round may cost: warm-up on a changed group size, and page lookups per token."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mtplx.engine.site import ReplaySite
from mtplx.kernels import qsa_rows_attend


def _plans(site: ReplaySite, monkeypatch) -> None:
    from mtplx.engine import runtime

    monkeypatch.setattr(runtime, "mode", lambda: "auto")
    monkeypatch.setattr(site, "_resolve_engine", lambda: SimpleNamespace())


def test_a_new_group_size_is_recorded_on_its_first_round(monkeypatch) -> None:
    site = ReplaySite("t.group", family_warm_calls=0)
    _plans(site, monkeypatch)
    family = (frozenset({"law"}), 1)
    # The step has never run here: its first size pays the warm calls.
    assert [site.plan(("B", 4), family=family) for _ in range(3)] == [False, False, True]
    site._note_live_family(family)
    # A stream ended or joined. Nothing is left to learn from an unrecorded round.
    assert site.plan(("B", 3), family=family) is True
    # Another step keeps its own warm calls.
    assert site.plan(("B", 3, "plain"), family=(frozenset({"law"}), 0)) is False


def test_other_sites_keep_their_one_warm_call(monkeypatch) -> None:
    site = ReplaySite("t.single")
    _plans(site, monkeypatch)
    site._note_live_family("f")
    assert [site.plan("bigger bank", family="f") for _ in range(2)] == [False, True]


def test_paged_value_read_looks_a_page_up_once_per_token() -> None:
    source, why = qsa_rows_attend._library_templates_paged()
    if source is None:
        pytest.skip(why)
    # Two loops over tokens, one lookup each, none inside a column loop.
    assert source.count("mtplx_page_table[mtplx_page]") == 2
    assert source.count("inter[tn] = mtplx_row[tn];") == 2
    for loop in source.split("for (int tn = 0; tn < TN; tn++) {")[1:]:
        assert "mtplx_page_table" not in loop.split("}")[0]
