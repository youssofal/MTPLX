"""The suite runs on MTPLX's defaults and never touches the developer's live state.

tests/conftest.py drops the operator's MTPLX_* switches before collection
(PR #644), including MTPLX_SSD_SESSION_CACHE=off, so the SSD session bank a
default server opens must live in the test's scratch directory, not in the
developer's real ~/.mtplx/session-bank.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import pytest

from mtplx.server.openai import parse_args


def test_a_default_server_opens_a_scratch_session_bank():
    args = parse_args(["--model", "models/example", "--warmup-tokens", "0"])
    bank = Path(args.ssd_session_cache_dir).expanduser().resolve()
    assert bank != (Path.home() / ".mtplx" / "session-bank").resolve()
    assert "hermetic-mtplx" in str(bank)


def test_kernel_checks_are_not_kept_in_the_developers_own_list():
    from mtplx.engine.selfcheck_cache import default_cache_path
    from mtplx.kernel_selfcheck import _resolve_verdict_table_path

    for path in (default_cache_path(), _resolve_verdict_table_path()):
        assert "hermetic-mtplx" in str(path)


def test_operator_lane_switches_do_not_reach_the_tests():
    # Run with MTPLX_SEGMENTED_KV=1 in the shell to see this matter. The
    # value is read into a name first: a failed assert on os.environ.get()
    # prints the whole environment, tokens included.
    segmented_kv = os.environ.get("MTPLX_SEGMENTED_KV")
    assert segmented_kv is None


def test_the_m1_m4_rehearsal_switch_reaches_the_tests():
    # The release gate runs a subset with MLX_METAL_GPU_ARCH=applegpu_g16s
    # and MTPLX_FORCE_GPU_FAMILY_FALLBACK=1; MLX keeps its variable, so the
    # pair must survive together or the subset rehearses nothing.
    if os.environ.get("MLX_METAL_GPU_ARCH") == "applegpu_g16s":
        fallback = os.environ.get("MTPLX_FORCE_GPU_FAMILY_FALLBACK")
        assert fallback == "1"


@pytest.fixture
def _moves_to_the_cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


_DEVICES = []


@pytest.mark.parametrize("turn", ["fakes the way back", "comes after it"])
def test_a_test_cannot_leave_the_next_one_on_another_device(turn, monkeypatch, request):
    """The fixture's way back goes through the fake: only the suite's own clean-up is left to undo the move."""
    _DEVICES.append(mx.default_device())
    assert _DEVICES[0] == _DEVICES[-1]
    if turn == "fakes the way back":
        request.getfixturevalue("_moves_to_the_cpu")
        monkeypatch.setattr(mx, "set_default_device", lambda device: None)


@pytest.mark.skipif(not mx.metal.is_available(), reason="MLX keeps no freed buffers without Metal")
def test_a_file_leaves_nothing_to_the_next(tmp_path):
    (tmp_path / "test_first.py").write_text(
        "import mlx.core as mx\n"
        "from mtplx import ple_row_gather as rows\n"
        "def test_leaves_a_freed_buffer_and_a_models_decision():\n"
        "    mx.eval(mx.zeros((64 << 20,), dtype=mx.uint8))\n"
        "    rows.set_active_ple_pin_decision(rows.resolve_ple_pin_policy(\n"
        "        total_ram_bytes=128 << 30, model_weights_bytes=0, ngram_path=None))\n"
        "def test_both_stay_for_the_same_file():\n"
        "    assert mx.get_cache_memory() >= 64 << 20\n"
        "    assert rows.active_ple_pin_decision() is not None\n"
    )
    (tmp_path / "test_second.py").write_text(
        "import mlx.core as mx\n"
        "from mtplx import ple_row_gather as rows\n"
        "def test_starts_without_them():\n"
        "    assert mx.get_cache_memory() < 1 << 20\n"
        "    assert rows.active_ple_pin_decision() is None\n"
    )
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "tests.conftest", "-p", "no:cacheprovider", str(tmp_path)],
        cwd=Path(__file__).parents[1], capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]


def test_no_test_is_replaced_by_a_later_one_of_its_name():
    """Python keeps the last of two functions with one name: the first never runs, and nothing says so."""
    twice = {}
    for path in Path(__file__).parent.rglob("test_*.py"):
        names = re.findall(r"^(?:async )?def (test_\w+)\(", path.read_text(encoding="utf-8"), re.M)
        if len(names) > len(set(names)):
            twice[path.name] = sorted({name for name in names if names.count(name) > 1})
    assert twice == {}
