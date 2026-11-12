"""Streamed turns on the tiny Flash-Next pack record when their reader saw the
model think and answer (``reasoning_tokens``, ``reasoning_s``, ``first_visible_s``
in the request-log row, written before ``[DONE]``).

Needs the tiny long pack (TINY_FLASH_NEXT_PACKS, as test_e2e_server_tiny.py): 150
reasoning tokens, the think close, 60 answer tokens. One fresh server process, the
tree's own ``mtplx serve`` argv: a thinking turn at the server's effort and a turn
with thinking off. This pack never calls a tool; the tool-call-only turn is in
tests/test_stream_thinking_time.py.
"""

from __future__ import annotations

import os
from pathlib import Path

import mlx.core as mx
import pytest
from thinking_time_scenarios import run_isolated

_PACKS = os.environ.get("TINY_FLASH_NEXT_PACKS", "")
_PACK = Path(_PACKS) / "tiny-flash-next-long" if _PACKS else None
_TREE = Path(__file__).resolve().parents[2]

pytestmark = [
    pytest.mark.skipif(
        _PACK is None or not (_PACK / "config.json").exists(),
        reason="set TINY_FLASH_NEXT_PACKS to a folder holding tiny-flash-next-long",
    ),
    pytest.mark.skipif(not mx.metal.is_available(), reason="needs the GPU"),
]


@pytest.fixture(scope="module")
def turns(tmp_path_factory):
    work = tmp_path_factory.mktemp("thinking-time")
    result = run_isolated(tree=_TREE, pack=_PACK, work=work / "work", out=work / "result.json")
    assert Path(result["mtplx_file"]).resolve().is_relative_to(_TREE)
    return {turn["name"]: turn for turn in result["turns"]}


def test_a_thinking_turn_records_its_reasoning_and_its_first_answer(turns):
    turn = turns["thinking"]
    row = turn["row"]
    assert turn["row_found_at_done"]
    assert row["reasoning_tokens"] == turn["usage_reasoning_tokens"] == 150
    assert turn["streamed_reasoning_chars"] > 0 and turn["streamed_answer_chars"] > 0
    # Times are rounded to 0.1 ms in the row.
    assert row["ttft_s"] - 1e-3 <= row["reasoning_s"] < row["first_visible_s"]


def test_a_turn_without_thinking_is_visible_at_its_first_token(turns):
    turn = turns["no_thinking"]
    row = turn["row"]
    assert turn["row_found_at_done"]
    assert row["reasoning_tokens"] == 0 and row["reasoning_s"] is None
    assert row["ttft_s"] - 1e-3 <= row["first_visible_s"] < row["ttft_s"] + 0.5
