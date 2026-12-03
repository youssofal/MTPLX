"""A growing session's next bank capacity on the native executor (12 Nov 2026).

On the rows-gather lane the fixed-M4 bank is rounded up to a capacity bucket,
so a session that grows past a bucket edge meets the same verify step at a new
capacity: a new geometry for the executor's site. Once the step has served a
live program at one capacity, the next capacity waits only the round that grew
the bank, not the geometry's warm calls (``site._FAMILY_WARM_CALLS``). This
file pins, on the tiny random pack on the rows-gather lane (512-row buckets):

* every round gives the bits of the same session with the executor off;
* at the first capacity the step goes native after its warm calls and its
  ramp (two recordings, the second of which seals the program, and the
  first-use check); past the edge after the one round that grew the bank, one
  recording when the first capacity's live program launches the same kernels
  in the same order (``steady_by_kin``; two recordings when it does not), and
  the check.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

import mtplx.generation as generation
import mtplx.graphbank as graphbank
from mtplx.attention_context import attention_phase, model_forward_kind
from mtplx.cache_state import snapshot_untrimmable_cache_lazy
from mtplx.engine import runtime as engine_runtime
from test_qwen4_fixed_m4_copy_windows import (  # noqa: F401 - the fixture is used by name
    PROMPT,
    _assert_same_rounds,
    _bits,
    _captures,
    _qsa,
    _rows_gather,
    _state,
    lane,
)
from test_qwen4_fixed_m4_verify_exactness import _runtime

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="bfloat16 expert gathers need the GPU")
needs_engine = pytest.mark.skipif(not engine_runtime.available(), reason="the compiled executor is not built")

WARM = 6
# Four-row rounds keeping three tokens: the 440-token prompt's 512-row bank is
# grown to the next bucket after about twenty rounds.
PLAN = ((4, 3),) * 34


def _four_row_session(rt):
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
            logits, hidden, _ = bank.forward_fixed_m4(
                mx.array([ids]), host_input_ids=ids, completion_tokens=completion,
                committed_count=len(completion), cache=cache,
            )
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
        paths.append("native" if bank._native_last else "mlx")
    return rounds, paths


@gpu
@needs_engine
def test_the_next_capacity_of_a_live_step_skips_its_warm_calls(lane):
    _rows_gather(lane)
    lane.setenv("MTPLX_NATIVE_ENGINE_WARM_CALLS", str(WARM))
    lane.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    rt = _runtime()
    rounds, paths = _four_row_session(rt)
    report = rt._mtplx_native_verify_site.report()
    lane.setenv("MTPLX_NATIVE_ENGINE", "0")
    reference, off = _four_row_session(rt)
    assert set(off) == {"mlx"}
    _assert_same_rounds(rounds, reference)

    capacities = sorted({r["capacity"] for r in rounds})
    assert len(capacities) == 2, capacities
    first, second = ([p for r, p in zip(rounds, paths) if r["capacity"] == c] for c in capacities)
    # The first capacity: warm calls, two recordings, the check, then native to the edge.
    assert first.index("native") >= WARM + 3 and set(first[first.index("native"):]) == {"native"}
    # Past the edge: the round that grew the bank, one recording the first capacity's live program vouches
    # for (two when it launches other kernels there), the check, then native.
    assert second.index("native") in (1 + 2, 1 + 3) and set(second[second.index("native"):]) == {"native"}
    if second.index("native") == 1 + 2:
        assert report["steady_by_kin"] == 1
    assert report["fallback"].get("key_new") == 1
    assert report["programs_live"] == 2
