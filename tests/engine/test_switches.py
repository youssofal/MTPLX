"""The engine's switch table is what the source reads, and nothing needs setting."""

from __future__ import annotations

import re
from pathlib import Path

from mtplx.engine import runtime, site, switches
from mtplx.kernels import launch_cuts, one_read_rows, prompt_attention, prompt_rows, prompt_seen

TREE = Path(__file__).resolve().parents[2]
PACKAGE = TREE / "mtplx"
_NAME = re.compile(r"MTPLX_NATIVE_ENGINE[A-Z0-9_]*")


def _source() -> dict[Path, str]:
    return {path: path.read_text(encoding="utf-8") for path in PACKAGE.rglob("*.py")}


def test_every_engine_switch_the_source_reads_is_in_the_table_and_the_reverse():
    read: set[str] = set()
    for path, text in _source().items():
        if path.name == "switches.py":
            continue
        read |= {name.rstrip("_") for name in _NAME.findall(text)}
    engine_rows = {name for name in switches.NAMES if name.startswith("MTPLX_NATIVE_ENGINE")}
    assert read == engine_rows
    # The rows that are not the engine's own name are read somewhere too.
    everything = "\n".join(text for path, text in _source().items() if path.name != "switches.py")
    for name in switches.NAMES - engine_rows:
        assert name in everything, name


def test_each_row_has_a_kind_and_says_what_unset_means():
    assert len(switches.NAMES) == len(switches.SWITCHES)
    for row in switches.SWITCHES:
        assert row.kind in {"rollback", "diagnostic", "lever"}, row.name
        assert row.unset and row.what, row.name


def test_the_table_states_the_defaults_the_code_has(monkeypatch):
    for name in switches.NAMES:
        monkeypatch.delenv(name, raising=False)
    unset = {row.name: row.unset for row in switches.SWITCHES}
    assert runtime.mode() == "auto"
    assert unset["MTPLX_NATIVE_ENGINE_DISPATCH"] == runtime.DEFAULT_DISPATCH == "hybrid"
    assert unset["MTPLX_NATIVE_ENGINE_BARRIERS"] == runtime.DEFAULT_BARRIERS == "minimal"
    assert unset["MTPLX_NATIVE_ENGINE_SPLIT"] == str(runtime.DEFAULT_SPLIT) == "256"
    assert unset["MTPLX_NATIVE_ENGINE_QUIET_TOKENS"] == str(site.QUIET_TOKENS)
    assert unset["MTPLX_NATIVE_ENGINE_WARM_CALLS"] == str(site.WARM_CALLS)
    assert unset["MTPLX_NATIVE_ENGINE_PROGRAMS"] == str(site._DEFAULT_PROGRAMS)
    assert unset["MTPLX_NATIVE_ENGINE_PROGRAM_MB"] == str(site._DEFAULT_PROGRAM_BYTES >> 20)
    assert site.replay_allowed() is True
    assert switches.set_now() == {}
    launch_cuts.load_all()
    served = {name for name in launch_cuts.CUTS if launch_cuts.requested(name)}
    # The one-read products join the cuts when a model loads, on M1 and M2 alone, the others with the first prompt that takes them.
    later = {one_read_rows.CUT, prompt_rows.CUT, prompt_attention.CUT, prompt_seen.CUT}
    assert served | later == set(launch_cuts.DEFAULT_ON)


def test_a_set_switch_is_reported(monkeypatch):
    for name in switches.NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_DISPATCH", "concurrent")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_PROFILE", " ")  # blank is unset
    assert switches.set_now() == {"MTPLX_NATIVE_ENGINE_DISPATCH": "concurrent"}
    from mtplx.engine.sites_qwen4 import process_report

    assert process_report()["switches_set"] == {"MTPLX_NATIVE_ENGINE_DISPATCH": "concurrent"}
