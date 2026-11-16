"""Real client turns through the whole server on a tiny Flash-Next pack:
engine off against engine on.

Needs a tiny pack on disk, so it is skipped unless TINY_FLASH_NEXT_PACKS names
a folder that holds ``tiny-flash-next-long`` (a tiny random Flash-Next whose
turns reason for about 150 tokens, answer and end by themselves; built by the
night's harness). Each arm is one fresh process with a user's clean environment
(``server_scenarios.run_isolated``): the server is the tree's own, started with
the argv and environment its ``mtplx serve`` resolves, at its own sampler
(temperature 1.0, top-p 0.95, top-k 20) and reasoning effort (xhigh).

Covered here: an answer that runs to its natural end with nothing capped,
restored turns (session bank, then the SSD tier from a second process), a
request with tools and its tool-result turn, a stop string, a client budget
that ends on a short round, two conversations interleaved, and a request after
an abandoned stream. Images are not: the tiny pack has no vision tower (the
image verify route is in test_e2e_verify_site.py; a real image is checked on
the real pack).
"""

from __future__ import annotations

import os
from pathlib import Path

import mlx.core as mx
import pytest
from server_scenarios import run_isolated

from mtplx.engine import runtime as engine_runtime

_PACKS = os.environ.get("TINY_FLASH_NEXT_PACKS", "")
_PACK = Path(_PACKS) / "tiny-flash-next-long" if _PACKS else None

pytestmark = [
    pytest.mark.skipif(
        _PACK is None or not (_PACK / "config.json").exists(),
        reason="set TINY_FLASH_NEXT_PACKS to a folder holding tiny-flash-next-long",
    ),
    pytest.mark.skipif(not mx.metal.is_available(), reason="needs the GPU"),
]

# What a call that is not native may be counted as: the calls a new geometry
# owes (the MLX path alone, two recordings, the sealing, the bit check), a
# request's first round when its state arrives as strided views (fenced since
# 10 Nov: site.STRIDED_INPUTS), and a round that finds a state bank still held
# by someone else: the executor never writes into an array another holder
# could read, and MLX copies it, as it always did. A writer of the turn
# before can still hold one when the next request's first round comes, which
# on a busy Mac it does (the gate of 16 November: one such round, on a loaded
# machine only).
OWED = {"warming", "key_new", "recording", "sealing", "verifying", "strided_inputs", "state_shared"}


class _Arms:
    """Each arm runs once, in its own process, when a test first asks for it."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._done: dict[tuple, dict] = {}

    def get(self, engine: str, executor: str = "auto", phase: int = 1, **env) -> dict:
        key = (engine, executor, phase, tuple(sorted(env.items())))
        if key not in self._done:
            label = f"{engine}-{executor}" + ("-" + "-".join(env.values()) if env else "")
            work = self.root / label
            if phase == 2:
                self.get(engine, executor, 1, **env)  # phase 1 wrote this arm's SSD bank
            self._done[key] = run_isolated(
                pack=_PACK, work=work, engine=engine, executor=executor, phase=phase,
                out=work / f"result-phase{phase}.json", env=env,
            )
        return self._done[key]


@pytest.fixture(scope="module")
def arms(tmp_path_factory):
    return _Arms(tmp_path_factory.mktemp("server-arms"))


def _executors():
    out = ["stand_in"]
    if engine_runtime.available():
        out.append("native")
    return out


def _by_name(result: dict) -> dict[str, dict]:
    return {record["name"]: record for record in result["records"]}


@pytest.mark.parametrize("executor", _executors())
def test_every_turn_is_the_same_with_the_engine_on(arms, executor):
    off, on = arms.get("0"), arms.get("auto", executor)
    assert on["executor"] == executor
    names = [r["name"] for r in off["records"]]
    assert names == [r["name"] for r in on["records"]]
    for before, after in zip(off["records"], on["records"]):
        assert after["same"] == before["same"], before["name"]
        # (The abandoned stream writes no row; the stop-string turn's row is
        # not matched by this harness, so that turn is compared by its
        # response alone.)
        if before["name"] not in ("cancelled_stream", "stop_string"):
            assert before["log_row_found"] and after["log_row_found"]


def test_the_answer_runs_to_its_natural_end_with_nothing_capped(arms):
    for result in (arms.get("0"), arms.get("auto", "stand_in")):
        turn = _by_name(result)["natural_end_1"]["same"]
        assert turn["finish_reason"] == "stop"
        assert turn["completion_tokens"] > 150  # about 150 reasoning tokens, then the answer
        assert turn["reasoning"] and turn["content"]
        assert turn["reasoning_effort"] == "xhigh"
        assert turn["effective_sampler"] == [1.0, 0.95, 20]
        assert not turn["server_cap_applied"] and not turn["context_cap_applied"]
        assert turn["accepted_drafts"] > 20 and turn["rejected_drafts"] >= 1


@pytest.mark.parametrize("executor", _executors())
def test_most_verify_calls_are_native_and_the_rest_are_owed(arms, executor):
    on = arms.get("auto", executor)
    records = _by_name(on)
    total_calls = total_native = 0
    for name, record in records.items():
        report = record["native_engine"]
        if report is None:
            continue
        assert report["programs_refused"] == {}, name
        assert set(report["fallback"]) <= OWED, (name, report["fallback"])
        # Every compiled verify call of the request went through the site.
        assert report["calls"] == record["same"]["compiled_calls"], name
        total_calls += report["calls"]
        total_native += report["native"]
    assert total_calls > 300 and total_native / total_calls > 0.8
    # A turn at a geometry the process has already checked is native on
    # every round a program can serve: all but one first round, whose state
    # is strided or still held by a writer of the turn before.
    again = records["natural_end_1_again"]["native_engine"]
    assert set(again["fallback"]) <= {"strided_inputs", "state_shared"}
    assert again["native"] >= again["calls"] - 1
    health = on["health_native_engine"]
    assert health["mode"] == "auto"
    assert health["sites"]["qwen4.verify"]["native"] >= total_native


@pytest.mark.parametrize("executor", _executors())
def test_restored_turns_reuse_the_cache_as_before(arms, executor):
    off, on = _by_name(arms.get("0")), _by_name(arms.get("auto", executor))
    # The turn this pack restores from the session bank is the tool-result
    # turn (its prefix is the tool request). The follow-up turns of the other
    # scenarios prefill cold on this pack and are compared as such.
    assert off["tool_result"]["same"]["cached_tokens"] > 0
    assert off["tool_result"]["same"]["session_restore_mode"] != "cold"
    for name in off:
        if "same" not in off[name] or "cached_tokens" not in off[name]["same"]:
            continue
        assert on[name]["same"]["cached_tokens"] == off[name]["same"]["cached_tokens"], name
        assert on[name]["same"]["session_restore_mode"] == off[name]["same"]["session_restore_mode"]


@pytest.mark.parametrize("executor", _executors())
def test_a_turn_restored_from_the_ssd_tier_by_a_new_process(arms, executor):
    off = _by_name(arms.get("0", phase=2))
    on = _by_name(arms.get("auto", executor, phase=2))
    for name in ("ssd_turn_1_again", "ssd_turn_2"):
        assert on[name]["same"] == off[name]["same"], name
    assert off["ssd_turn_1_again"]["same"]["ssd_cache_hit"] is True
    assert off["ssd_turn_1_again"]["same"]["cached_tokens"] > 0
    assert on["ssd_turn_2"]["native_engine"]["programs_refused"] == {}


def test_two_sessions_taking_turns_at_once_each_restore_their_own_conversation(arms):
    """Two conversations send their turns at the same moment: on the serial lane one waits for the other's answer,
    and when its turn comes it restores its own conversation from the bank, never cold and never as a background
    request (the next turn of each restores at least the 512-token block prefix of its own first message)."""

    for result in (arms.get("0"), arms.get("auto", "stand_in")):
        records = _by_name(result)
        for second in ("turns_a_2", "turns_b_2"):
            same = records[second]["same"]
            assert same["cached_tokens"] >= 512, (second, same["cached_tokens"], same["session_restore_mode"],
                                                  same["cache_miss_reason"])
            assert same["session_restore_mode"] not in ("cold", "background_bypass"), (
                second, same["session_restore_mode"])


def test_the_tool_turns_carry_their_tools(arms):
    on = _by_name(arms.get("auto", "stand_in"))
    assert on["tool_request"]["same"]["request_tool_count"] == 1
    assert on["tool_result"]["same"]["request_tool_count"] == 1
    assert on["tool_request"]["native_engine"]["native"] >= 1


def test_the_stop_string_cuts_the_answer(arms):
    on = _by_name(arms.get("auto", "stand_in"))
    stopped, natural = on["stop_string"], on["natural_end_1"]
    assert stopped["same"]["finish_reason"] == "stop"
    assert stopped["stop_word"].strip() not in (stopped["same"]["content"] or "")
    assert len(stopped["same"]["content"] or "") < len(natural["same"]["content"])


def test_a_client_budget_ends_on_a_short_round_as_in_2123(arms):
    on = _by_name(arms.get("auto", "stand_in"))["client_budget_41"]
    assert on["same"]["completion_tokens"] == 41 and on["same"]["finish_reason"] == "length"
    assert on["same"]["effective_max_tokens"] == 41


def test_a_request_after_an_abandoned_stream(arms):
    on = _by_name(arms.get("auto", "stand_in"))
    assert on["cancelled_stream"]["info"]["chunks"] >= 12
    assert on["after_cancel"]["same"]["finish_reason"] in ("length", "stop")
    assert on["after_cancel"]["native_engine"]["programs_refused"] == {}


@pytest.mark.skipif(not engine_runtime.available(), reason="the compiled executor is not built")
def test_shadow_mode_through_the_server_finds_no_mismatch(arms):
    off, shadow = arms.get("0"), arms.get("shadow", "native")
    for before, after in zip(off["records"], shadow["records"]):
        assert after["same"] == before["same"], before["name"]
        report = after["native_engine"]
        if report is not None:
            assert report["native"] == 0 and "shadow_mismatches" not in report, before["name"]
    site = shadow["health_native_engine"]["sites"]["qwen4.verify"]
    assert site["shadow_checks"] > 100 and "shadow_mismatches" not in site
