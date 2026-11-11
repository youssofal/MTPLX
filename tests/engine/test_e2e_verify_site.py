"""The verify-forward site inside the real generation loop, on a tiny Flash-Next.

Every case runs with the engine off (the 2.12.3 path) and on, and the tokens
and the verify logits of every round must be the same bit for bit. Each case
runs against the compiled executor when it is built, and against a stand-in
that replays by calling the compiled MLX function again (see ``e2e_tiny``), so
the site's policy is exercised in the product loop either way.

Sampled at temperature 1.0, top-p 0.95, top-k 20; greedy is an extra arm.
"""

from __future__ import annotations

import hashlib
import os

import mlx.core as mx
import numpy as np
import pytest
from e2e_tiny import (
    GREEDY,
    NATIVE,
    TEXT_IDS,
    bank_report,
    bind_runtime,
    build_pack,
    generate,
    image_prompt,
    native_report,
    real_engine_available,
)

import mtplx.graphbank as graphbank
from mtplx import demotions

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(),
    reason="bfloat16 expert gathers need the GPU; the CPU has no exact full-model lane",
)

EXECUTORS = [
    "stand_in",
    pytest.param(
        "native",
        marks=pytest.mark.skipif(
            not real_engine_available(), reason="the compiled executor is not built"
        ),
    ),
]


@pytest.fixture(scope="module")
def pack():
    smoke, model, rows, restore = build_pack()
    yield smoke, model, rows, restore
    restore()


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


class _LogitTap:
    """A hash of the verify logits and hidden of every round, in order."""

    def __init__(self, monkeypatch):
        self.rounds: list[str] = []
        real = graphbank.CompiledVerifyBank.forward_fixed_m4
        tap = self

        def tapped(bank, *args, **kwargs):
            logits, hidden, captures = real(bank, *args, **kwargs)
            mx.eval(logits, hidden)
            digest = hashlib.blake2b(digest_size=12)
            for array in (logits, hidden):
                digest.update(np.asarray(array.astype(mx.float32)).tobytes())
            tap.rounds.append(digest.hexdigest())
            return logits, hidden, captures

        monkeypatch.setattr(graphbank.CompiledVerifyBank, "forward_fixed_m4", tapped)

    def take(self) -> list[str]:
        rounds, self.rounds = self.rounds, []
        return rounds


# What a new geometry owes before it is native, with these tests' settings
# (one warm call, no quiet start): the MLX path alone once, two recordings
# that agree, the sealing, the bit check. Five calls.
OWED = {"warming": 1, "recording": 2, "sealing": 1, "verifying": 1}
OWED_CALLS = sum(OWED.values())


def _first_round(executor: str) -> dict:
    """What the FIRST verify round of a request is counted as when the
    geometry already has a live program.

    At the exact width (``MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET=0``, 2.12.3's
    bank) the state arrives on a request's first round as strided views of
    the buffers the prefill left. The compiled executor sees that layout: it
    is a geometry of its own, and since 10 Nov it is fenced
    (``site.STRIDED_INPUTS``): MLX serves that one round and it is counted.
    The stand-in executor cannot see strides. With the bank rounded up to its
    bucket (the default with the engine on) the bank is the prefill's rows
    padded into an array of its own, and there is no such round.
    """

    exact = os.environ.get("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "") == "0"
    return {"strided_inputs": 1} if executor == "native" and exact else {}


def _reference(pack, monkeypatch, tap, **request):
    """The same request with the engine switched off: 2.12.3's path, 2.12.3's bank."""

    bucket = os.environ.get("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET")
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "0")
    rt, site = bind_runtime(pack, monkeypatch, executor="stand_in")
    result = generate(pack, rt, monkeypatch, **request)
    report = native_report(result)
    assert report["mode"] == "0" and report["native"] == 0
    assert set(report["fallback"]) == {"disabled"}
    assert site.stand_in.recordings == 0 and site.stand_in.runs == 0
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE")
    if bucket is None:
        monkeypatch.delenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET")
    else:
        monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", bucket)
    return result, tap.take()


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("sampler", [NATIVE, GREEDY], ids=["native_sampler", "greedy"])
@pytest.mark.parametrize("commit", ["reforward", "family"])
def test_engine_on_gives_the_tokens_and_logits_of_engine_off(
    pack, monkeypatch, executor, sampler, commit
):
    if commit == "family":
        # The product profile's commit after a rejection (each recurrent
        # layer replayed over the kept rows, lazily); the other arm is the
        # rollback and re-forward the switch leaves when it is unset.
        monkeypatch.setenv("MTPLX_FAMILY_CAPTURE_COMMIT", "1")
    tap = _LogitTap(monkeypatch)
    off, off_rounds = _reference(pack, monkeypatch, tap, sampler=sampler)
    rt, _site = bind_runtime(pack, monkeypatch, executor=executor)
    on = generate(pack, rt, monkeypatch, sampler=sampler)
    assert on.tokens == off.tokens and len(on.tokens) == 48
    assert tap.take() == off_rounds  # every round's logits and hidden, bit for bit
    bank, report = bank_report(on), native_report(on)
    # Every compiled verify call was counted by the site; the ones MLX
    # served were the geometry's first call, two recorded calls, the sealing
    # and the checked call.
    assert report["calls"] == bank["compiled_calls"] >= 8
    assert report["fallback"] == OWED
    assert report["native"] == report["calls"] - OWED_CALLS
    assert report["programs_built"] == 1 and report["programs_refused"] == {}
    assert bank["fallback_calls"] == 0


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("sampler", [NATIVE, GREEDY], ids=["native_sampler", "greedy"])
def test_a_commit_handed_to_mlx_early_changes_no_token_and_no_logit(
    pack, monkeypatch, executor, sampler
):
    """After a native round the commit is evaluated when it is made, not at
    the next verify call (the default; MTPLX_NATIVE_ENGINE_EARLY_COMMIT=0
    restores the wait). Same graph, so the same tokens and the same logits
    and hidden rows in every round; and the rounds MLX serves (the geometry's
    first calls) keep the shipped sequence."""

    monkeypatch.setenv("MTPLX_FAMILY_CAPTURE_COMMIT", "1")  # the product profile's commit
    tap = _LogitTap(monkeypatch)
    off, off_rounds = _reference(pack, monkeypatch, tap, sampler=sampler, max_tokens=96)
    rt, _site = bind_runtime(pack, monkeypatch, executor=executor)
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE_EARLY_COMMIT", raising=False)
    on = generate(pack, rt, monkeypatch, sampler=sampler, max_tokens=96)
    assert on.tokens == off.tokens
    assert tap.take() == off_rounds
    bank, report = bank_report(on), native_report(on)
    assert report["programs_refused"] == {} and report["fallback"] == OWED
    # A commit is handed over early only once the lane's last call was native
    # (the last rounds of a token budget, of fewer than four rows, are not
    # the lane's: their commits follow a native call and are counted too).
    assert 0 < bank["native_early_commits"] <= report["calls"]
    # A second request in the bucket: native from its first round, still equal.
    tap.take()
    again = generate(pack, rt, monkeypatch, sampler=sampler, max_tokens=96)
    assert again.tokens == off.tokens and tap.take() == off_rounds
    assert native_report(again)["fallback"] == {}
    # Switched off, nothing is handed over.
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_EARLY_COMMIT", "0")
    plain = generate(pack, rt, monkeypatch, sampler=sampler, max_tokens=96)
    assert plain.tokens == off.tokens and "native_early_commits" not in bank_report(plain)


@pytest.mark.parametrize("executor", EXECUTORS)
def test_at_the_exact_width_the_first_round_is_left_to_mlx(pack, monkeypatch, executor):
    """The bank 2.12.3 allocated: the fence on strided inputs, in the real loop."""

    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "0")
    tap = _LogitTap(monkeypatch)
    off, off_rounds = _reference(pack, monkeypatch, tap)
    rt, _site = bind_runtime(pack, monkeypatch, executor=executor)
    on = generate(pack, rt, monkeypatch)
    assert on.tokens == off.tokens and tap.take() == off_rounds
    report = native_report(on)
    assert report["fallback"] == OWED and report["programs_refused"] == {}
    # The same request again: its geometry has a live program, so the site
    # takes every round, and the first one arrives as views of the prefill's
    # buffers. The compiled executor sees that; the stand-in cannot.
    again = generate(pack, rt, monkeypatch)
    assert again.tokens == off.tokens and tap.take() == off_rounds
    report = native_report(again)
    first = _first_round(executor)
    assert first == ({"strided_inputs": 1} if executor == "native" else {})
    assert report["fallback"] == first
    assert report["native"] == report["calls"] - len(first)
    assert report["programs_refused"] == {}


@pytest.mark.parametrize("executor", EXECUTORS)
def test_a_short_answer_never_pays_and_then_rides_a_long_ones_program(pack, monkeypatch, executor):
    """The product's own wait: nothing is recorded or checked in an answer's first 96 tokens."""

    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "96")
    tap = _LogitTap(monkeypatch)
    off_short, _ = _reference(pack, monkeypatch, tap)
    off_long, off_long_rounds = _reference(pack, monkeypatch, tap, max_tokens=160)
    rt, site = bind_runtime(pack, monkeypatch, executor=executor)

    short = generate(pack, rt, monkeypatch)
    report = native_report(short)
    assert short.tokens == off_short.tokens
    assert report["native"] == 0 and report["programs_built"] == 0
    assert report["fallback"] == {"warming": 1, "request_start": report["calls"] - 1}

    tap.take()
    long = generate(pack, rt, monkeypatch, max_tokens=160)
    assert long.tokens == off_long.tokens and tap.take() == off_long_rounds
    report = native_report(long)
    assert report["programs_built"] == 1 and report["programs_refused"] == {}
    assert report["fallback"]["request_start"] >= 8 and report["native"] >= 5
    assert set(report["fallback"]) == {"request_start", "recording", "sealing", "verifying"}
    # Two recordings make a program. When the first carries a launch the
    # second does not (seen on the real pack: 1,182 launches, then 1,181), the
    # site keeps the shorter and records once more, and counts that.
    rechecks = report.get("rechecks", 0)
    assert rechecks <= 1 and report["fallback"]["recording"] == 2 + rechecks

    # The bucket's program is live now: a short answer is native from its first round.
    again = generate(pack, rt, monkeypatch)
    report = native_report(again)
    assert again.tokens == off_short.tokens
    assert report["fallback"] == {} and report["native"] == report["calls"] >= 8
    assert site.report()["programs_live"] == 1


@pytest.mark.parametrize("executor", EXECUTORS)
def test_a_second_request_of_the_same_geometry_is_native_from_its_first_round(
    pack, monkeypatch, executor
):
    tap = _LogitTap(monkeypatch)
    off, _ = _reference(pack, monkeypatch, tap)
    rt, _site = bind_runtime(pack, monkeypatch, executor=executor)
    first = generate(pack, rt, monkeypatch)
    second = generate(pack, rt, monkeypatch)
    assert first.tokens == off.tokens and second.tokens == off.tokens
    report = native_report(second)
    first = _first_round(executor)
    # Native from the first round the program can serve: every round but the
    # fenced first one.
    assert report["fallback"] == first
    assert report["native"] == report["calls"] - len(first)
    assert report["programs_built"] == 0  # the first request's program served


@pytest.mark.parametrize("executor", EXECUTORS)
def test_an_image_turn_replays_at_the_share_of_a_text_turn(pack, monkeypatch, executor):
    ids, table, delta = image_prompt(18)
    tap = _LogitTap(monkeypatch)
    off_image, off_rounds = _reference(
        pack, monkeypatch, tap, ids=ids, table=table, delta=delta
    )
    off_text, _ = _reference(pack, monkeypatch, tap)

    rt, site = bind_runtime(pack, monkeypatch, executor=executor)
    text = generate(pack, rt, monkeypatch)
    tap.take()
    image = generate(pack, rt, monkeypatch, ids=ids, table=table, delta=delta)
    assert image.tokens == off_image.tokens and text.tokens == off_text.tokens
    assert tap.take() == off_rounds
    assert image.stats.fixed_m4_admission["positions"] == "vision_delta"
    text_report, image_report = native_report(text), native_report(image)
    # The image request is its own geometry (one more input, the rotary
    # delta): it pays the same calls a text geometry pays, no more.
    first = _first_round(executor)
    assert first == {}
    assert image_report["fallback"] == {"key_new": 1, "recording": 2, "sealing": 1, "verifying": 1}
    assert sum(image_report["fallback"].values()) == sum(text_report["fallback"].values())
    assert image_report["native"] == image_report["calls"] - OWED_CALLS
    assert text_report["native"] == text_report["calls"] - OWED_CALLS
    assert image_report["programs_refused"] == {}
    assert image_report["keys"] == 2 * (1 + len(first))
    # Warm, an image turn is native on every round a text turn is.
    again = generate(pack, rt, monkeypatch, ids=ids, table=table, delta=delta)
    assert again.tokens == off_image.tokens
    warm_text = generate(pack, rt, monkeypatch)
    assert native_report(again)["fallback"] == first == native_report(warm_text)["fallback"]
    assert native_report(again)["native"] == native_report(again)["calls"] - len(first)
    assert "vision_request_eager_verify" not in image.stats.demotions


@pytest.mark.parametrize("executor", EXECUTORS)
def test_shadow_mode_checks_every_round_and_finds_nothing(pack, monkeypatch, executor):
    tap = _LogitTap(monkeypatch)
    off, _ = _reference(pack, monkeypatch, tap)
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "shadow")
    rt, _site = bind_runtime(pack, monkeypatch, executor=executor)
    shadow = generate(pack, rt, monkeypatch)
    assert shadow.tokens == off.tokens
    report = native_report(shadow)
    assert report["mode"] == "shadow" and report["native"] == 0
    assert report["shadow_checks"] == report["calls"] - OWED_CALLS >= 5
    assert "shadow_mismatches" not in report and report["programs_refused"] == {}


@pytest.mark.parametrize("executor", EXECUTORS)
def test_rounds_switched_between_the_two_paths_at_random_stay_identical(
    pack, monkeypatch, executor
):
    tap = _LogitTap(monkeypatch)
    off, off_rounds = _reference(pack, monkeypatch, tap, max_tokens=96)
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_MIXED", "11")
    rt, _site = bind_runtime(pack, monkeypatch, executor=executor)
    mixed = generate(pack, rt, monkeypatch, max_tokens=96)
    assert mixed.tokens == off.tokens and tap.take() == off_rounds
    report = native_report(mixed)
    assert report["native"] >= 4 and report["fallback"]["mixed"] >= 4


@pytest.mark.parametrize("executor", EXECUTORS)
def test_a_turn_that_outgrows_its_bank_records_the_new_geometry(pack, monkeypatch, executor):
    """A capacity edge is a new key: recorded again, nothing wrong in between.

    At the exact width, where the bank grows with every grant; rounded up to
    its bucket this turn's bank never grows (the test after this one).
    """

    monkeypatch.setenv("MTPLX_QWEN4_FIXED_M4_DENSE_BUCKET", "0")
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY_GROWTH_RESERVE", "16")
    tap = _LogitTap(monkeypatch)
    off, off_rounds = _reference(pack, monkeypatch, tap, max_tokens=96)
    rt, _site = bind_runtime(pack, monkeypatch, executor=executor)
    on = generate(pack, rt, monkeypatch, max_tokens=96)
    assert on.tokens == off.tokens and tap.take() == off_rounds
    bank, report = bank_report(on), native_report(on)
    assert bank["fixed_m4_capacity_transitions"] >= 2
    assert report["programs_built"] >= 2 and report["programs_refused"] == {}
    assert report["fallback"].get("key_new", 0) >= 1 and report["native"] >= 2


@pytest.mark.parametrize("executor", EXECUTORS)
def test_inside_its_bucket_a_turn_that_outgrows_its_grants_keeps_its_program(
    pack, monkeypatch, executor
):
    """The parent's grants grow as in 2.12.3; the bank and its program stay."""

    monkeypatch.setenv("MTPLX_COMPILED_VERIFY_GROWTH_RESERVE", "16")
    tap = _LogitTap(monkeypatch)
    off, off_rounds = _reference(pack, monkeypatch, tap, max_tokens=96)
    assert bank_report(off)["fixed_m4_capacity_transitions"] >= 2
    rt, _site = bind_runtime(pack, monkeypatch, executor=executor)
    on = generate(pack, rt, monkeypatch, max_tokens=96)
    assert on.tokens == off.tokens and tap.take() == off_rounds
    bank, report = bank_report(on), native_report(on)
    assert bank["fixed_m4_capacity_transitions"] == 0
    assert report["programs_built"] == 1 and report["programs_refused"] == {}
    assert report["fallback"] == OWED


@pytest.mark.parametrize("executor", EXECUTORS)
def test_a_stop_token_ends_both_arms_at_the_same_token(pack, monkeypatch, executor):
    tap = _LogitTap(monkeypatch)
    free, _ = _reference(pack, monkeypatch, tap)
    stop = free.tokens[30]
    off, off_rounds = _reference(pack, monkeypatch, tap, stop_token_ids={stop})
    assert off.tokens[-1] == stop and len(off.tokens) < 48
    rt, _site = bind_runtime(pack, monkeypatch, executor=executor)
    on = generate(pack, rt, monkeypatch, stop_token_ids={stop})
    assert on.tokens == off.tokens and tap.take() == off_rounds
    assert native_report(on)["native"] >= 1


@pytest.mark.parametrize("executor", EXECUTORS)
def test_a_cancelled_answer_leaves_the_site_usable(pack, monkeypatch, executor):
    class Cancelled(Exception):
        pass

    tap = _LogitTap(monkeypatch)
    off, _ = _reference(pack, monkeypatch, tap)
    rt, site = bind_runtime(pack, monkeypatch, executor=executor)
    for cancel_after in (3, 7, 22):
        seen = []

        def callback(*args, **kwargs):
            seen.append(1)
            if len(seen) >= cancel_after:
                raise Cancelled()

        with pytest.raises(Cancelled):
            generate(pack, rt, monkeypatch, token_callback=callback)
    after = generate(pack, rt, monkeypatch)
    assert after.tokens == off.tokens
    report = site.report()
    assert report["programs_refused"] == {} and report["native"] >= 5


@pytest.mark.parametrize("executor", EXECUTORS)
def test_two_conversations_interleaved_share_the_site(pack, monkeypatch, executor):
    other = [4, 6, 8, 10] + list(range(60, 90))
    tap = _LogitTap(monkeypatch)
    off_a, _ = _reference(pack, monkeypatch, tap)
    off_b, _ = _reference(pack, monkeypatch, tap, ids=other, seed=77)
    rt, site = bind_runtime(pack, monkeypatch, executor=executor)
    first = _first_round(executor)
    results = []
    for _turn in range(3):
        results.append(generate(pack, rt, monkeypatch))
        results.append(generate(pack, rt, monkeypatch, ids=other, seed=77))
    assert all(r.tokens == off_a.tokens for r in results[0::2])
    assert all(r.tokens == off_b.tokens for r in results[1::2])
    # Two conversations in one bucket: one program serves both, and after it
    # has been checked once every round of both conversations is native.
    for result in results[1:]:
        report = native_report(result)
        assert report["fallback"] == first == {}
        assert report["native"] == report["calls"]
    assert site.report()["programs_live"] == 1
    assert site.report()["programs_refused"] == {}


@pytest.mark.parametrize("executor", EXECUTORS)
def test_rounds_of_fewer_than_four_rows_keep_the_2123_route(pack, monkeypatch, executor):
    """The lane compiles four rows; a shorter last round is 2.12.3's eager forward."""

    tap = _LogitTap(monkeypatch)
    for max_tokens in (41, 42, 43):
        off, _ = _reference(pack, monkeypatch, tap, max_tokens=max_tokens)
        rt, _site = bind_runtime(pack, monkeypatch, executor=executor)
        on = generate(pack, rt, monkeypatch, max_tokens=max_tokens)
        tap.take()
        assert on.tokens == off.tokens and len(on.tokens) == max_tokens
        bank, report = bank_report(on), native_report(on)
        assert report["calls"] == bank["compiled_calls"]
        assert bank["calls"] - bank["compiled_calls"] == sum(
            on.stats.demotions.get(name, 0) for name in ("fixed_m4_uncompiled_round",)
        )


def test_a_wrong_program_is_refused_at_first_use_and_the_answer_is_unchanged(pack, monkeypatch):
    """One flipped bit in the check's replay: refused, MLX serves, same tokens."""

    tap = _LogitTap(monkeypatch)
    off, off_rounds = _reference(pack, monkeypatch, tap)
    rt, site = bind_runtime(pack, monkeypatch, executor="stand_in")
    site.stand_in.flip_bit_on_run = 1
    on = generate(pack, rt, monkeypatch)
    assert on.tokens == off.tokens and tap.take() == off_rounds
    report = native_report(on)
    assert report["native"] == 0
    assert report["programs_refused"] == {"bit_mismatch": 1}
    assert report["fallback"]["refused:bit_mismatch"] == report["calls"] - OWED_CALLS
    assert report["last_refusal"]["code"] == "bit_mismatch"


def test_record_only_dumps_the_program_and_serves_from_mlx(pack, monkeypatch, tmp_path):
    tap = _LogitTap(monkeypatch)
    off, _ = _reference(pack, monkeypatch, tap)
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_DUMP", str(tmp_path))
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_REPLAY", "0")
    rt, _site = bind_runtime(pack, monkeypatch, executor="stand_in")
    on = generate(pack, rt, monkeypatch)
    assert on.tokens == off.tokens
    report = native_report(on)
    assert report["native"] == 0 and report["replay"] is False
    assert report["fallback"]["record_only"] == report["calls"] - 2
    assert len(list(tmp_path.glob("qwen4_verify-*.ir.json"))) == 1
    assert len(list(tmp_path.glob("qwen4_verify-*.summary.json"))) == 1
