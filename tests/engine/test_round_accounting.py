"""Every verify round of a request has a path and a reason in the request log.

``native_rounds`` is the object the server writes into each request log row
(``mtplx.server.openai._native_rounds``): how many rounds the native executor
replayed, how many the MLX path served, and why, by count. Here it is read
off whole requests through the generation loop on the tiny Flash-Next: a text
turn and an image turn, sampled at the model's own sampler and greedy, with
the engine on, switched off, and with no usable compiled module (a pure
wheel, or a module that failed its start check). The answer is the same in
every arm; only the accounting differs.

The same file runs under the M1 to M4 rehearsal switch in the release gate
(``tests/engine`` is part of that subset), and the tool-call turn and the
turn restored from the SSD session cache are read from real request log rows
in ``test_e2e_server_tiny.py``.
"""

from __future__ import annotations

import os

import mlx.core as mx
import pytest
from e2e_tiny import (
    GREEDY,
    NATIVE,
    bind_runtime,
    build_pack,
    generate,
    image_prompt,
    real_engine_available,
)

from mtplx import demotions, graphbank
from mtplx.engine import runtime as engine_runtime
from mtplx.server.openai import _native_rounds

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the GPU")

EXECUTORS = [
    "stand_in",
    pytest.param(
        "native",
        marks=pytest.mark.skipif(not real_engine_available(), reason="no compiled module here"),
    ),
]
# What the site may count for a round MLX served while the engine is on: the
# calls a new geometry owes once, and nothing else.
OWED = {"warming", "key_new", "recording", "sealing", "verifying", "strided_inputs", "request_start"}
# Rounds the compiled lane itself runs eager, with their reason.
LANE = {"fixed_m4_short_window", "not_offered"}


@pytest.fixture(scope="module")
def pack():
    built = build_pack()
    yield built
    built[-1]()


@pytest.fixture(autouse=True)
def _lane(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith(("MTPLX_QWEN4_", "MTPLX_NATIVE_ENGINE")) or name in {
            "MTPLX_COMPILED_VERIFY",
            "MTPLX_STATE_REBASE_EVERY",
            "MTPLX_FAMILY_CAPTURE_COMMIT",
            "MTPLX_COMPILED_VERIFY_GROWTH_RESERVE",
        }:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setattr(graphbank, "_compiled_verify_bits_gate_ok", lambda _rt: True)
    demotions.reset()
    yield
    demotions.reset()


def _is_draft_reason(key: str) -> bool:
    return key.startswith("draft_") or key in {
        "greedy_chain_eager",
        "exact_draft_step_non_native",
        "vocab_guard_full",
    }


def _verify_reasons(report: dict) -> dict[str, int]:
    return {k: v for k, v in report["mlx_reasons"].items() if not _is_draft_reason(k)}


def _rounds(result) -> dict:
    report = _native_rounds(result.stats.to_dict())
    assert report is not None
    # The whole point: nothing is left without a path, and the parts add up.
    # Law 2 reports draft-stage declines (`draft_*`, `greedy_chain_eager`) separately
    # alongside verify-stage declines so neither stage's fallbacks are hidden.
    assert report["rounds"] == result.stats.verify_calls > 0
    assert report["native"] + report["mlx"] == report["rounds"]
    verify_reasons = _verify_reasons(report)
    draft_reasons = {k: v for k, v in report["mlx_reasons"].items() if _is_draft_reason(k)}
    site_native = int(
        (((result.stats.graphbank or {}).get("compiled_verify") or {}).get("native_engine") or {}).get("native")
        or 0
    )
    draft_native = int(result.stats.draft_native_rounds or 0)
    draft_misses = report["rounds"] - draft_native
    if not draft_reasons:
        assert sum(verify_reasons.values()) == report["mlx"]
    else:
        assert sum(verify_reasons.values()) == report["rounds"] - site_native
        assert sum(draft_reasons.values()) == draft_misses
    assert report["native_share"] == round(report["native"] / report["rounds"], 4)
    return report


def _reference(pack, monkeypatch, **request):
    """The same request with the engine off: 2.12.3's path."""

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "0")  # 2.12.3's exact bank
    rt, _site = bind_runtime(pack, monkeypatch, executor="stand_in")
    result = generate(pack, rt, monkeypatch, **request)
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE")
    monkeypatch.delenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET")
    return result


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("sampler", [NATIVE, GREEDY], ids=["native_sampler", "greedy"])
@pytest.mark.parametrize("turn", ["text", "image"])
def test_a_turn_counts_its_native_rounds_and_names_the_rest(pack, monkeypatch, executor, sampler, turn):
    request: dict = {"sampler": sampler}
    if turn == "image":
        ids, table, delta = image_prompt(18)
        request.update(ids=ids, table=table, delta=delta)
    off = _reference(pack, monkeypatch, **request)
    off_rounds = _rounds(off)
    assert off_rounds["engine"] == "off" and off_rounds["native"] == 0
    assert set(_verify_reasons(off_rounds)) <= {"disabled"} | LANE
    assert off_rounds["mlx_reasons"]["disabled"] >= off_rounds["rounds"] - 2

    rt, _site = bind_runtime(pack, monkeypatch, executor=executor)
    cold = generate(pack, rt, monkeypatch, **request)
    assert cold.tokens == off.tokens
    cold_rounds = _rounds(cold)
    assert cold_rounds["engine"] == "on"
    assert cold_rounds["rounds"] == off_rounds["rounds"]
    assert set(_verify_reasons(cold_rounds)) <= OWED | LANE
    cold_verify_native = int(
        (((cold.stats.graphbank or {}).get("compiled_verify") or {}).get("native_engine") or {}).get("native")
        or 0
    )
    assert cold_verify_native > 0
    if int(cold.stats.draft_native_rounds or 0) > 0:
        assert cold_rounds["native"] > 0
    else:
        # Law 2: native_round_pct = min(draft, verify), so an unbound draft stage
        # honestly clamps combined native to 0 while naming its draft-stage reason.
        assert cold_rounds["native"] == 0
        assert any(_is_draft_reason(k) for k in cold_rounds["mlx_reasons"])

    # The second turn of the same geometry: native verify on every round the lane
    # compiles, and the request log says so.
    warm = generate(pack, rt, monkeypatch, **request)
    assert warm.tokens == off.tokens
    warm_rounds = _rounds(warm)
    assert set(_verify_reasons(warm_rounds)) <= LANE | {"strided_inputs"}
    warm_verify_native = int(
        (((warm.stats.graphbank or {}).get("compiled_verify") or {}).get("native_engine") or {}).get("native")
        or 0
    )
    assert warm_verify_native >= warm_rounds["rounds"] - 2
    assert warm_verify_native / warm_rounds["rounds"] > cold_verify_native / cold_rounds["rounds"]
    if int(warm.stats.draft_native_rounds or 0) > 0:
        assert warm_rounds["native"] >= warm_rounds["rounds"] - 2
        assert warm_rounds["native_share"] > cold_rounds["native_share"]
    else:
        assert warm_rounds["native"] == 0
        assert warm_rounds["native_share"] == 0.0
        assert any(_is_draft_reason(k) for k in warm_rounds["mlx_reasons"])


def test_a_native_context_copy_counts_once_in_the_request():
    rounds = _native_rounds({
        "verify_calls": 3, "context_copy_rounds": 2,
        "graphbank": {"compiled_verify": {
            "copy_rounds_offered": 2, "native_engine": {"native": 2, "fallback": {"recording": 1}},
        }},
    })
    assert rounds["native"] == 2 and rounds["mlx_reasons"] == {"recording": 1}


@pytest.mark.parametrize(
    "why",
    ["module_missing", "module_unusable: _engine.so: start check: kernel table differs"],
    ids=["pure_wheel", "start_check_failed"],
)
@pytest.mark.parametrize("sampler", [NATIVE, GREEDY], ids=["native_sampler", "greedy"])
def test_with_no_usable_module_the_stock_path_serves_and_the_row_says_why(pack, monkeypatch, why, sampler):
    off = _reference(pack, monkeypatch, sampler=sampler)

    monkeypatch.setattr(engine_runtime, "available", lambda: False)
    monkeypatch.setattr(engine_runtime, "unavailable", lambda: why)
    from mtplx.engine import sites_qwen4
    from mtplx.qwen4_fixed_verify import install_qwen4_fixed_verify_route

    smoke, model, _rows, _restore = pack
    rt = smoke._tiny_runtime(model)
    install_qwen4_fixed_verify_route(rt)
    lines: list[str] = []
    site = sites_qwen4.verify_site(rt)
    site._log = lines.append

    result = generate(pack, rt, monkeypatch, sampler=sampler)
    # Never an error, and the same answer.
    assert result.tokens == off.tokens
    rounds = _rounds(result)
    assert rounds["native"] == 0 and rounds["engine"] == f"unavailable: {why}"
    assert set(_verify_reasons(rounds)) <= {"unavailable"} | LANE
    assert rounds["mlx_reasons"]["unavailable"] >= rounds["rounds"] - 2
    # Said once in the server log, and in /health for as long as it lasts.
    assert sum("native engine unavailable" in line for line in lines) == 1
    health = sites_qwen4.process_report()
    assert health["available"] is False and health["unavailable"] == why


def test_a_request_with_no_compiled_lane_is_counted_too():
    rounds = _native_rounds({"verify_calls": 12, "context_copy_rounds": 2, "graphbank": {}})
    assert rounds["rounds"] == 12 and rounds["native"] == 0 and rounds["mlx"] == 12
    assert rounds["mlx_reasons"] == {"copy_round": 2, "no_compiled_lane": 10}
    assert _native_rounds({"verify_calls": 0}) is None


def test_generic_compiled_copy_rounds_are_counted_on_the_site_that_served_them():
    bank = {"compiled_copy_calls": 2, "native_engine": {"native": 3, "fallback": {"warming": 1}}}
    rounds = _native_rounds({"verify_calls": 4, "context_copy_rounds": 2, "graphbank": {"compiled_verify": bank}})
    assert rounds["native"] == 3 and rounds["mlx_reasons"] == {"warming": 1}


def test_a_round_given_back_under_load_is_not_a_difference_these_tests_see():
    """The executor gives a round back when a state bank is still held at the
    moment it looks (MLX's completed-buffer handler, late on a busy machine).
    The end-to-end tests compare a request's counts exactly, so their report
    counts such a round as the native round it would have been on a quiet
    machine, keeps the count, and fails when there are more than a few."""

    from types import SimpleNamespace

    import e2e_tiny

    def result(fallback: dict, native: int, calls: int):
        site = {"fallback": fallback, "native": native, "calls": calls}
        return SimpleNamespace(stats=SimpleNamespace(graphbank={"compiled_verify": {"native_engine": site}}))

    quiet = e2e_tiny.native_report(result({"warming": 1}, 9, 10))
    loaded = e2e_tiny.native_report(result({"warming": 1, "state_shared": 1}, 8, 10))
    assert "given_back_under_load" not in quiet
    assert loaded.pop("given_back_under_load") == 1
    assert loaded == quiet
    with pytest.raises(AssertionError, match="held state bank"):
        e2e_tiny.native_report(result({"state_shared": e2e_tiny.LOAD_ROUNDS_ALLOWED + 1}, 6, 10))


def test_a_recording_made_again_under_load_is_not_a_difference_these_tests_see():
    """The late handler inside a recording: one launch more than the next
    recording has, so the site records a third time and counts a recheck
    (seen on the real pack, 1,182 launches then 1,181, and in this suite beside
    two other model jobs on 16 November: 191 then 190)."""

    from types import SimpleNamespace

    import e2e_tiny

    def result(site: dict):
        return SimpleNamespace(stats=SimpleNamespace(graphbank={"compiled_verify": {"native_engine": site}}))

    owed = {"warming": 1, "recording": 2, "sealing": 1, "verifying": 1}
    quiet = e2e_tiny.native_report(result({"fallback": dict(owed), "native": 5, "calls": 10}))
    loaded = e2e_tiny.native_report(
        result({"fallback": owed | {"recording": 3}, "native": 4, "calls": 10, "rechecks": 1})
    )
    assert "recorded_again_under_load" not in quiet
    assert loaded.pop("recorded_again_under_load") == 1 and loaded.pop("rechecks") == 1
    assert loaded == quiet
    with pytest.raises(AssertionError, match="recordings were made again"):
        e2e_tiny.native_report(
            result({"fallback": {"recording": 6}, "native": 0, "calls": 10, "rechecks": 4})
        )
