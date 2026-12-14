"""A census of the 35B's recorded verify program on the compiled executor.

On the tiny Qwen3.5-MoE (``tests/a3b_tiny_synth.py``) through the real
generation loop, with the fixtures of ``test_qwen35_verify_site.py``: the
switch ``MTPLX_NATIVE_ENGINE_PROFILE=forms`` names the pinned buffers and
times every dispatch form of each recorded program, the barrier-free forms on
zeroed working memory, without changing the answer or the program.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import pytest

pytest.importorskip("mlx_lm.models.qwen3_5_moe")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2e_tiny import real_engine_available  # noqa: E402
from test_qwen35_verify_site import (  # noqa: E402,F401 - fixtures by name
    _RoundTap,
    _answer,
    _fresh_site,
    _lane,
    _reference,
    runtime,
)

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="bfloat16 expert gathers need the GPU")


@gpu
@pytest.mark.skipif(not real_engine_available(), reason="the compiled executor is not built")
def test_a_census_times_every_form_and_leaves_the_program_as_it_was(runtime, monkeypatch, tmp_path):
    """``MTPLX_NATIVE_ENGINE_PROFILE=forms`` on the compiled executor: each
    recorded verify program gets its pinned buffers named and every census
    form timed (the barrier-free ones on zeroed working memory, interleaved),
    the serving replay after the barrier-free forms equals the one before bit
    for bit, and the answer is today's."""

    import json

    from mtplx import system_memory
    from mtplx.engine import site as site_module
    from mtplx.engine.tools import census

    # Suite isolation stubs system_memory._reader to None, and room_for_check_copies
    # fails closed when host memory is unreadable. Install a hermetic healthy reading
    # so the real shed-floor guard stays active while dump-only profiling copies banks.
    monkeypatch.setattr(
        system_memory,
        "_reader",
        lambda: system_memory.SystemMemory(
            available_bytes=32 * system_memory.GIB,
            total_bytes=64 * system_memory.GIB,
            level_percent=80,
            free_bytes=16 * system_memory.GIB,
            file_backed_bytes=16 * system_memory.GIB,
            wired_bytes=8 * system_memory.GIB,
            compressor_bytes=0,
            swap_used_bytes=0,
        ),
    )

    tap = _RoundTap(monkeypatch)
    reference, _ = _reference(runtime, monkeypatch, tap)
    dump = tmp_path / "dump"
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_DUMP", str(dump))
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_PROFILE", "forms")
    # As the census windows boot: record, build and dump, never replay. With
    # replay on, the first-use check runs on the live state banks in place,
    # and the profile (which writes into its inputs) is skipped and said so.
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_REPLAY", "0")
    _fresh_site(runtime, monkeypatch, "native")
    answer = _answer(runtime)
    assert answer.tokens == reference.tokens
    forms = sorted(dump.glob("*.forms.json"))
    assert forms
    for path in forms:
        data = json.loads(path.read_text())
        assert (data["order"], data["fill"]) == ("interleaved", 0)
        assert data["after_check"]["compared"] and data["floor_suspect"] is False, data["after_check"]
        assert len(data["forms"]) == len(site_module._CENSUS_FORMS) + 1
        assert not [row for row in data["forms"] if "declined" in row], data["forms"]
        pins = json.loads(path.with_name(path.name.replace(".forms.json", ".pins.json")).read_text())
        assert pins["named"] > 0
    report = census.blocks_report(dump)
    assert report["programs"] and all(prog["effects"]["barriers"] is not None for prog in report["programs"])
