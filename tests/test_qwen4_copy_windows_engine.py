"""Copy windows decided by the native executor (the default since 12 Nov).

A copy window takes the fixed-M4 lane's compiled step only for the calls the
executor takes (a live program serves it, or it is the window's turn to be
recorded, sealed or checked); every other call keeps the eager forward, which
costs less than the compiled step through MLX at copy widths. This file pins,
on the tiny random pack on the rows-gather lane:

* every round, whichever path served it, gives the eager window's logits,
  hidden rows, captures and state bit for bit;
* a window's warm calls run eager and are counted under the window's own
  receipt (``fixed_m4_copy_windows.eager``), not as declined verify calls of
  the site; then the executor records, seals, checks and serves the window;
* with the executor off every window runs eager (``engine_off``), and with
  ``MTPLX_FIXED_M4_COPY_WINDOWS=0`` the batched lane never offers one.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

import mtplx.graphbank as graphbank
from mtplx.attention_context import attention_phase, model_forward_kind
from mtplx.cache_state import snapshot_untrimmable_cache_lazy
from mtplx.engine import runtime as engine_runtime
from test_qwen4_fixed_m4_copy_windows import (  # noqa: F401 - the fixture is used by name
    LADDER,
    PROMPT,
    _assert_same_rounds,
    _bits,
    _captures,
    _qsa,
    _rows_gather,
    _session,
    _state,
    lane,
)
from test_qwen4_fixed_m4_verify_exactness import _runtime

import mtplx.generation as generation

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="bfloat16 expert gathers need the GPU")
needs_engine = pytest.mark.skipif(not engine_runtime.available(), reason="the compiled executor is not built")

# Every round a copy window at one ladder width, then the four-row round the
# lane needs to stay proven: enough calls of one geometry to pass its warm
# calls, two recordings, the sealing and the check, and serve natively.
PLAN = tuple(((4, 3),) + ((9, 2), (4, 3)) * 8 + ((13, 13), (4, 1)) * 2)


def _engine_session(rt):
    """``PLAN`` through the product entry, the eager forward whenever the entry
    gives the window back: every round's bits and the path that served it."""

    model = rt.model
    hidden_variant = generation._resolve_runtime_base_hidden_variant(rt, None)
    cache = model.make_cache()
    rt.forward_ar(mx.array([PROMPT]), cache=cache, return_hidden=True)
    bank = graphbank.CompiledVerifyBank(rt, max_verify_len=4, request_max_tokens=4096)
    bank.install_fixed_m4(cache, prompt_ids=PROMPT, hidden_variant=hidden_variant)
    completion: list[int] = []
    rounds, paths = [], []
    for step, (width, keep) in enumerate(PLAN):
        ids = [(step * 13 + j * 7 + 1) % 128 for j in range(width)]
        before = snapshot_untrimmable_cache_lazy(cache)
        bank.reserve_fixed_m4_window(cache, committed_count=len(completion), window_tokens=width)
        with (
            attention_phase("decode_verify"),
            model_forward_kind("target_verify"),
            model.verify_capture_scope(),
        ):
            if width == 4:
                logits, hidden, _ = bank.forward_fixed_m4(
                    mx.array([ids]), host_input_ids=ids, completion_tokens=completion,
                    committed_count=len(completion), cache=cache,
                )
                path = "four"
            else:
                replayed = bank.replay_fixed_m4_copy_window(
                    mx.array([ids]), widths=LADDER, host_input_ids=ids,
                    completion_tokens=completion, committed_count=len(completion), cache=cache,
                )
                if replayed is None:
                    logits, hidden = rt.forward_ar(
                        mx.array([ids]), cache=cache, return_hidden=True,
                        hidden_variant=hidden_variant,
                    )
                    path = "eager"
                else:
                    logits, hidden = replayed
                    path = "native" if bank._native_last else "compiled"
        record = {
            "width": width, "capacity": _qsa(cache)[0].capacity,
            "logits": _bits(logits), "hidden": _bits(hidden), **_captures(cache),
        }
        assert model.language_model.model.commit_verified_window(
            cache, before.states, keep_tokens=keep, verified_tokens=width,
        )
        completion.extend(ids[:keep])
        record.update(_state(cache))
        rounds.append(record)
        paths.append(path)
    return rounds, paths, bank


def _eager_reference(rt):
    rounds, _bank, _moved = _session(rt, route="eager", plan=PLAN)
    return rounds


@gpu
@needs_engine
def test_the_executor_decides_and_every_round_is_the_eager_window(lane):
    _rows_gather(lane)
    lane.delenv("MTPLX_FIXED_M4_COPY_WINDOWS", raising=False)  # the default
    lane.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", "2")
    lane.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    rt = _runtime()
    rounds, paths, bank = _engine_session(rt)
    site_calls = rt._mtplx_native_verify_site.report()["calls"]
    reference = _eager_reference(rt)
    _assert_same_rounds(rounds, reference)
    nine = [path for (width, _keep), path in zip(PLAN, paths) if width == 9]
    # Two warm calls eager; the calls that record, seal and check run the
    # compiled step; then the executor serves the window.
    assert nine[:2] == ["eager", "eager"]
    assert "native" in nine and nine[-1] == "native"
    report = bank.to_dict()["fixed_m4_copy_windows"]
    assert set(report["eager"]) <= {"engine_warming", "engine_key_new"}
    assert sum(report["eager"].values()) == paths.count("eager")
    # The site counted the calls it took and the four-row rounds, and no
    # declined call for a window it was only asked about (that window is an
    # eager copy round in the request's own accounting).
    assert site_calls == len(paths) - paths.count("eager")


@gpu
def test_with_the_executor_off_every_window_is_eager(lane):
    _rows_gather(lane)
    lane.delenv("MTPLX_FIXED_M4_COPY_WINDOWS", raising=False)
    lane.setenv("MTPLX_NATIVE_ENGINE", "0")
    rt = _runtime()
    rounds, paths, bank = _engine_session(rt)
    assert set(path for path in paths if path != "four") == {"eager"}
    report = bank.to_dict()["fixed_m4_copy_windows"]
    assert report["compiled"] == {} and set(report["eager"]) == {"engine_off"}
    _assert_same_rounds(rounds, _eager_reference(rt))


def test_zero_turns_the_lane_off(lane):
    lane.setenv("MTPLX_FIXED_M4_COPY_WINDOWS", "0")
    assert graphbank.fixed_m4_copy_windows_enabled() is False
    assert graphbank.fixed_m4_copy_windows_mode() == "off"
