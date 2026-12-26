"""What the fallback gate says about one row of the request log."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("fallback_gate", Path(__file__).resolve().parents[1] / "scripts/fallback_gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


DENSE = "qwen35.dense.verify"


def row(site: str | None, **changed) -> dict:
    whole = dict(prefill_native_steps=0, prefill_total_steps=3, draft_native_rounds=40, draft_total_rounds=40, verify_native_rounds=41,
                 verify_total_rounds=41, ar_native_rounds=0, ar_total_rounds=0, decline_counters={}, compiled_verify={"native_engine": {"site": site}})
    return {**whole, **changed}


def judged(*rows) -> list[dict]:
    """The gate's table for one run, which is one pack."""
    return gate.report([dict(r) for r in rows], [])[0]


ONE_WORD = dict(draft_native_rounds=0, draft_total_rounds=0, verify_native_rounds=0, verify_total_rounds=0, compiled_verify={})


def test_a_pack_without_a_prompt_step_is_judged_by_its_rounds():
    seen, one_word = judged(row(DENSE), row(None, **ONE_WORD))
    assert seen["ok"] and seen["prompt"] == [3, 3] and seen["read_by_mlx"] == 3
    assert one_word["ok"]  # an answer of one word has no round that names the pack's check


@pytest.mark.parametrize("changed", [dict(draft_native_rounds=39), dict(verify_native_rounds=40), dict(decline_counters={"native_site:key_new": 1})])
def test_one_round_outside_the_engine_fails_it_all_the_same(changed):
    assert [r["ok"] for r in judged(row(DENSE), row(DENSE, **changed))] == [True, False]


@pytest.mark.parametrize("site", ["qwen35.verify", "qwen4.verify", "nemochonk.verify", None])
def test_every_other_pack_fails_for_a_piece_of_prompt(site):
    seen, one_word, compiled = table = judged(row(site), row(None, **ONE_WORD), row(site, prefill_native_steps=3))
    assert not seen["ok"] and not one_word["ok"] and compiled["ok"]
    assert gate.prompts_by_mlx("Qwen4-35B", table) is None


def test_the_prompts_that_mlx_reads_have_a_line_of_their_own():
    table = judged(row(DENSE, prompt_tokens=9000, cached_tokens=8000), row(DENSE, prompt_tokens=590, cached_tokens=0), row(DENSE))
    assert gate.prompts_by_mlx("Qwen3.5-9B", table) == "Qwen3.5-9B: prompt read by MLX (by design, 1,590 tokens)"
