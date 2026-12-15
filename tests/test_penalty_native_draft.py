# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Presence/frequency penalties keep the native MTP draft (CPU only).

The draft proposal q drops the count penalties. The accept loop and the
residual use the penalized target p for each row, so the output law does not
change. The reference checks of the row law also pass without the change: they
pin the contract that the change relies on.
"""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

from itertools import product

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mtplx import generation as gen  # noqa: E402
from mtplx import qwen4_draft_device_chain as chain  # noqa: E402
from mtplx.fast_sampling import apply_penalties_mlx  # noqa: E402
from mtplx.sampling import SamplerConfig, apply_penalties, distribution_from_logits  # noqa: E402
from tests.tiny_mtpk import tiny_mtpk_runtime  # noqa: E402

PENALIZED = SamplerConfig(temperature=0.7, top_p=0.9, top_k=20, presence_penalty=1.5, frequency_penalty=-0.3)


def test_proposal_sampler_strips_only_count_penalties() -> None:
    q = gen._proposal_sampler(PENALIZED)
    assert q.presence_penalty == 0.0 and q.frequency_penalty == 0.0
    assert (q.temperature, q.top_p, q.top_k) == (0.7, 0.9, 20)
    assert PENALIZED.presence_penalty == 1.5  # the target sampler is not changed
    neutral = SamplerConfig(temperature=0.7, top_k=20)
    assert gen._proposal_sampler(neutral) is neutral


def test_proposal_sampler_passes_the_device_chain_penalty_decline() -> None:
    # claim_full declines a penalized draft sampler with "draft_penalties".
    # The proposal sampler gets past that check and binds a full-vocab plan.
    head = SimpleNamespace(weight=mx.zeros((64, 8), dtype=mx.float16))
    rt = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(_mtplx_frspec_saved_head=head)))
    plan, reason = chain.claim_full(rt, PENALIZED)
    assert plan is None and reason == "draft_penalties"
    plan, reason = chain.claim_full(rt, gen._proposal_sampler(PENALIZED))
    assert reason is None and plan is not None
    assert (plan.rows, plan.top_k, plan.temperature, plan.top_p) == (64, 20, 0.7, 0.9)


def test_per_row_penalized_row_matches_host_reference() -> None:
    # Reference: the accept loop builds Counter(tokens) + drafts[:i] for row i,
    # then apply_penalties_mlx.
    rng = np.random.default_rng(7)
    vocab, depth = 64, 3
    rows = rng.normal(size=(depth + 1, vocab)).astype(np.float32)
    tokens, drafts = [3, 5, 5, 9], [5, 11, 3]
    for presence, frequency in ((0.5, 0.0), (1.5, 0.25), (-0.5, 0.4), (3.0, 0.0)):
        for i in range(depth + 1):
            counts = Counter(tokens)
            counts.update(drafts[:i])
            got = np.asarray(apply_penalties_mlx(mx.array(rows[i]), counts, presence, frequency).astype(mx.float32))
            want = apply_penalties(rows[i].astype(np.float64), counts, presence, frequency)
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-5)
            assert int(np.argmax(got)) == int(np.argmax(want))


def test_penalized_argmax_moves_off_a_repeated_token() -> None:
    # Reference for the T=0 accept rule: a draft equal to the raw argmax must
    # be rejected when the penalty moves the argmax.
    row = np.zeros(16, dtype=np.float32)
    row[4], row[7] = 2.0, 1.8
    pen = apply_penalties_mlx(mx.array(row), Counter([4]), 0.5, 0.0)
    assert int(mx.argmax(mx.array(row)).item()) == 4
    assert int(mx.argmax(pen).item()) == 7


# --------------------------------------------------------------- end to end, T=0
#
# The model-free runtime of tests/tiny_mtpk.py: the target row is the same at
# every position and the MTP head always drafts ``mtp_token``. The greedy draft
# chain engages on this stub. No native engine and no weights.

# No exact or near ties under the cases below (the smallest gap is 0.05), and
# the penalized argmax leaves the raw argmax (token 1) within a few tokens.
_E2E_ROW = (0.0, 1.0, 0.75, 0.2)
_E2E_MAX_TOKENS = 12


def _e2e_oracle(presence: float, frequency: float) -> list[int]:
    """Sequential T=0 decode with the penalized row (float64 host reference)."""
    row = np.asarray(_E2E_ROW, dtype=np.float64)
    out: list[int] = []
    for _ in range(_E2E_MAX_TOKENS):
        out.append(int(np.argmax(apply_penalties(row, Counter(out), presence, frequency))))
    return out


def _e2e_run(monkeypatch, *, chain: bool, mtp_token: int, presence: float, frequency: float):
    # The eager arm is the old behavior: the greedy draft chain off, so the
    # drafts come from the eager reader, as on the base with penalties on.
    monkeypatch.setenv("MTPLX_GREEDY_DRAFT_CHAIN", "1" if chain else "0")
    rt, model = tiny_mtpk_runtime(mtp_token=mtp_token)
    row = mx.array(_E2E_ROW, dtype=mx.float32)
    model._logits = lambda length: mx.zeros((1, length, 4), dtype=mx.float32) + row
    return gen.generate_mtpk(
        rt,
        [0],
        max_tokens=_E2E_MAX_TOKENS,
        sampler=SamplerConfig(
            temperature=0.0, top_p=1.0, top_k=20,
            presence_penalty=presence, frequency_penalty=frequency,
        ),
        speculative_depth=3,
        mtp_history_policy="committed",
        verify_strategy="capture_commit",
        stop_token_ids=set(),
    )


def _e2e_fingerprint(out) -> dict:
    return {
        "tokens": list(out.tokens),
        "drafted_by_depth": list(out.stats.drafted_by_depth or []),
        "accepted_by_depth": list(out.stats.accepted_by_depth or []),
    }


def _greedy_chain_drafts(out) -> int:
    return sum(
        1
        for event in (out.stats.events or [])
        for draft in event.get("drafts", [])
        if draft.get("draft_core") == "greedy-chain"
    )


@pytest.mark.parametrize("mtp_token", [1, 2], ids=["draft-raw-argmax", "draft-other"])
@pytest.mark.parametrize(
    "presence,frequency",
    [(0.0, 0.0), (0.5, 0.0), (0.0, 0.3)],
    ids=["control-no-penalty", "presence-0.5", "frequency-0.3"],
)
def test_e2e_t0_greedy_draft_chain_equals_eager_with_penalties(
    monkeypatch, presence, frequency, mtp_token
) -> None:
    # The control row passes with and without the change. Without it, the
    # penalty rows fail at the engagement assert: the greedy draft chain gate
    # sends penalty requests to the eager reader.
    for knob in ("MTPLX_QWEN4_DRAFT_PROGRAM", "MTPLX_QWEN4_ROUND_PROGRAM", "MTPLX_V3_VERIFIER"):
        monkeypatch.setenv(knob, "0")
    monkeypatch.delenv("MTPLX_DROP_EVENTS", raising=False)  # the asserts read events
    for knob in ("MTPLX_GREEDY_TRIO_MAX_CONTEXT", "MTPLX_LOOP_GUARD", "MTPLX_SPECULATION_MODE"):
        monkeypatch.delenv(knob, raising=False)

    eager = _e2e_run(monkeypatch, chain=False, mtp_token=mtp_token, presence=presence, frequency=frequency)
    native = _e2e_run(monkeypatch, chain=True, mtp_token=mtp_token, presence=presence, frequency=frequency)

    want = _e2e_oracle(presence, frequency)
    if presence or frequency:
        # The case can see a raw-argmax accept bug: the penalized decode
        # leaves token 1, the raw argmax of every row.
        assert want != [1] * _E2E_MAX_TOKENS
    assert list(eager.tokens) == want
    assert list(native.tokens) == want
    assert _e2e_fingerprint(native) == _e2e_fingerprint(eager)
    assert _greedy_chain_drafts(eager) == 0
    assert _greedy_chain_drafts(native) > 0, "the native greedy draft chain did not run"


# ------------------------------------------------------------ end to end, T>0
#
# The same stub with a stub FR-Spec plan for the sampled device chain. The MTP
# head's row is one-hot, so the draft q at T>0 is not degenerate: rounds accept
# and reject, and the residual draws run.

_T_SAMPLER = SamplerConfig(temperature=0.8, top_p=1.0, top_k=4, presence_penalty=1.5, frequency_penalty=0.25)
_T_TOKENS = 3


class _StubHead:
    def __init__(self, ids: np.ndarray):
        self._ids = mx.array(ids.astype(np.int32))

    def arm_prescatter_capture(self, enabled: bool) -> None:
        pass

    def take_prescatter_row(self, dense):
        return dense.reshape(-1, dense.shape[-1])[-1]


def _install_sampled_chain(monkeypatch) -> list[SamplerConfig]:
    """Make the sampled chain claim succeed on the stub. Returns the draft samplers it saw."""
    seen: list[SamplerConfig] = []

    def claim(_rt, draft_sampler):
        seen.append(draft_sampler)
        ids = np.arange(4, dtype=np.int64)
        head = _StubHead(ids)
        return (
            chain.SampledChainPlan(
                head=head, ids_np=ids, ids_mx=head._ids, rows=4, vocab_rows=4,
                top_k=int(draft_sampler.top_k), temperature=float(draft_sampler.temperature),
                top_p=float(draft_sampler.top_p),
            ),
            None,
        )

    monkeypatch.setenv("MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN", "1")
    monkeypatch.setattr(gen._qwen4_sampled_chain, "claim", claim)
    return seen


def _sampled_runtime():
    rt, model = tiny_mtpk_runtime(mtp_token=1)
    rt.qwen4_relaxed_draft_ties = True
    row = mx.array(_E2E_ROW, dtype=mx.float32)
    model._logits = lambda length: mx.zeros((1, length, 4), dtype=mx.float32) + row
    return rt


def _sampled_run(rt, seed: int, sampler: SamplerConfig = _T_SAMPLER):
    return gen.generate_mtpk(
        rt,
        [0],
        max_tokens=_T_TOKENS,
        sampler=sampler,
        speculative_depth=3,
        mtp_history_policy="committed",
        verify_strategy="capture_commit",
        stop_token_ids=set(),
        seed=seed,
    )


def _sequence_law(sampler: SamplerConfig) -> dict[tuple[int, ...], float]:
    """Float64 law of the first ``_T_TOKENS`` tokens under the penalized target."""
    row = np.asarray(_E2E_ROW, dtype=np.float64)
    law: dict[tuple[int, ...], float] = {}
    for seq in product(range(4), repeat=_T_TOKENS):
        prob = 1.0
        for i, token in enumerate(seq):
            prob *= float(distribution_from_logits(row, sampler, token_counts=Counter(seq[:i]))[token])
        law[seq] = prob
    return law


def _chi_square(counts: Counter, law: dict[tuple[int, ...], float], n: int) -> tuple[float, int]:
    """Pearson statistic and degrees of freedom. Cells with expected < 5 are pooled."""
    stat, cells, pooled_obs, pooled_exp = 0.0, 0, 0, 0.0
    for key, prob in law.items():
        if n * prob >= 5:
            stat += (counts[key] - n * prob) ** 2 / (n * prob)
            cells += 1
        else:
            pooled_obs += counts[key]
            pooled_exp += n * prob
    if pooled_exp > 0:
        stat += (pooled_obs - pooled_exp) ** 2 / pooled_exp
        cells += 1
    return stat, cells - 1


@pytest.fixture
def _sampled_env(monkeypatch):
    for knob in ("MTPLX_QWEN4_DRAFT_PROGRAM", "MTPLX_QWEN4_ROUND_PROGRAM", "MTPLX_V3_VERIFIER", "MTPLX_ROUND_PROGRAM"):
        monkeypatch.setenv(knob, "0")
    monkeypatch.delenv("MTPLX_DROP_EVENTS", raising=False)
    for knob in ("MTPLX_GREEDY_TRIO_MAX_CONTEXT", "MTPLX_LOOP_GUARD", "MTPLX_SPECULATION_MODE"):
        monkeypatch.delenv(knob, raising=False)


def test_e2e_sampled_chain_engages_and_matches_serial_lane_with_penalties(monkeypatch, _sampled_env) -> None:
    # For each seed the sampled device chain gives the same tokens and accept
    # counts as the serial sampled reader (chain off). The chain claims with
    # the stripped proposal sampler. Without the change the chain declines
    # with "penalties".
    monkeypatch.setenv("MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN", "0")
    rt = _sampled_runtime()
    serial = [_sampled_run(rt, seed) for seed in range(8)]
    seen = _install_sampled_chain(monkeypatch)
    rt = _sampled_runtime()
    native = [_sampled_run(rt, seed) for seed in range(8)]
    for off, on in zip(serial, native, strict=True):
        assert on.stats.sampled_draft_chain_status == "installed"
        assert _e2e_fingerprint(on) == _e2e_fingerprint(off)
    assert sum(out.stats.sampled_draft_chain_rounds for out in native) > 0
    assert seen and all(s.presence_penalty == 0.0 and s.frequency_penalty == 0.0 for s in seen)
    drafted = sum(sum(out.stats.drafted_by_depth or []) for out in native)
    accepted = sum(sum(out.stats.accepted_by_depth or []) for out in native)
    assert 0 < accepted < drafted, "the case must exercise both accepts and residual draws"


def test_e2e_sampled_chain_output_law_is_the_penalized_target(monkeypatch, _sampled_env) -> None:
    # The output law over 600 fixed seeds is the float64 law of the penalized
    # target, not the law of the unpenalized target. The bound is 3x the
    # degrees of freedom (about 31 after pooling): far in the tail, p < 1e-6.
    # Fixed seeds make the result deterministic.
    _install_sampled_chain(monkeypatch)
    rt = _sampled_runtime()
    n = 600
    counts: Counter = Counter()
    engaged = 0
    for seed in range(n):
        out = _sampled_run(rt, seed)
        counts[tuple(out.tokens)] += 1
        engaged += int(out.stats.sampled_draft_chain_rounds > 0)
    assert engaged > n // 2
    unpenalized = SamplerConfig(temperature=0.8, top_p=1.0, top_k=4)
    stat, dof = _chi_square(counts, _sequence_law(_T_SAMPLER), n)
    assert stat < 3 * dof, (stat, dof)
    stat, dof = _chi_square(counts, _sequence_law(unpenalized), n)
    assert stat > 10 * dof, (stat, dof)


# --------------------------------------------------------------- round lane


@pytest.mark.parametrize("presence", [0.0, 1.5], ids=["no-penalty", "presence-1.5"])
def test_sampled_round_lane_declines_penalty_requests(monkeypatch, _sampled_env, presence) -> None:
    # The round lane decides on the device from raw rows and cannot apply the
    # counts. With the sampled chain open to penalty requests, the round lane
    # must decline them with its own "penalties" blocker.
    _install_sampled_chain(monkeypatch)
    monkeypatch.setenv("MTPLX_ROUND_PROGRAM", "1")
    sampler = SamplerConfig(temperature=0.8, top_p=1.0, top_k=4, presence_penalty=presence)
    out = _sampled_run(_sampled_runtime(), 0, sampler)
    assert out.stats.sampled_draft_chain_status == "installed"
    lane = [key for key in out.stats.round_decline_counters if key.startswith("round_lane:")]
    assert len(lane) == 1
    blockers = lane[0].removeprefix("round_lane:").split(",")
    assert ("penalties" in blockers) == bool(presence)
