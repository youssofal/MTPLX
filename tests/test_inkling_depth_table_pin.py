"""``MTPLX_INKLING_DEPTH_TABLE`` pins the depth controller's table for comparisons across loads (CPU)."""

from types import SimpleNamespace

from mtplx.models.inkling.fast import decoder
from mtplx.models.inkling.fast import draft as fast_draft


def test_the_table_is_timed_unless_pinned(monkeypatch, capsys):
    monkeypatch.delenv(decoder.DEPTH_TABLE_ENV, raising=False)
    assert decoder.pinned_round_costs(8) == (None, None)
    monkeypatch.setenv(decoder.DEPTH_TABLE_ENV, "rc6")
    table, detail = decoder.pinned_round_costs(8)
    assert table == tuple(fast_draft.RC6_COST_MS_2K) and detail == {"source": "pinned", "env": "rc6"}
    monkeypatch.setenv(decoder.DEPTH_TABLE_ENV, "22.5,27,31.5,36,40.5,45.5,50,54.5")
    assert decoder.pinned_round_costs(8)[0] == (22.5, 27.0, 31.5, 36.0, 40.5, 45.5, 50.0, 54.5)
    for bad in ("22.5,27", "fast", "22.5,-1,31.5,36,40.5,45.5,50,54.5"):
        monkeypatch.setenv(decoder.DEPTH_TABLE_ENV, bad)
        assert decoder.pinned_round_costs(8) == (None, None)
    assert capsys.readouterr().out.count("times its own table") == 3


def test_a_pinned_table_skips_the_load_timing(monkeypatch):
    monkeypatch.setenv(decoder.DEPTH_TABLE_ENV, "rc6")
    timed = []
    monkeypatch.setattr(decoder, "measure_round_costs", lambda *a, **k: timed.append(1) or (None, "timed"))
    rt = SimpleNamespace(drafter=SimpleNamespace(width=8), round_warm={})
    assert decoder.round_costs(rt) == (tuple(fast_draft.RC6_COST_MS_2K), {"source": "pinned", "env": "rc6"})
    assert timed == []
