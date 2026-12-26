# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Presence/frequency penalties keep native MTP and DFlash2 block drafting (CPU only).

The draft proposal q drops the count penalties. The accept loop and the
residual use the penalized target p for each row, so the output law does not
change. The reference checks of the row law also pass without the change: they
pin the contract that the change relies on.
"""

from __future__ import annotations

from collections import Counter
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from mtplx import generation as gen  # noqa: E402
from mtplx import qwen4_draft_device_chain as chain  # noqa: E402
from mtplx.block_draft import serve_loop as bd_serve  # noqa: E402
from mtplx.block_draft.model import BlockProposal  # noqa: E402
from mtplx.block_draft.spec import ProposalHead  # noqa: E402
from mtplx.fast_sampling import apply_penalties_mlx  # noqa: E402
from mtplx.kernels import sampler_law  # noqa: E402
from mtplx.sampling import SamplerConfig, apply_penalties, distribution_from_logits  # noqa: E402
from tests.tiny_mtpk import tiny_mtpk_runtime  # noqa: E402

PENALIZED = SamplerConfig(temperature=0.7, top_p=0.9, top_k=20, presence_penalty=1.5, frequency_penalty=-0.3)


def test_proposal_sampler_strips_what_only_the_check_needs() -> None:
    q = gen._proposal_sampler(PENALIZED)
    assert q.presence_penalty == 0.0 and q.frequency_penalty == 0.0
    assert (q.temperature, q.top_p, q.top_k) == (0.7, 0.9, 20)
    shaped = SamplerConfig(temperature=0.7, top_p=0.9, top_k=20, min_p=0.1, repetition_penalty=1.2, logit_bias=((3, 1.0),))
    assert gen._proposal_sampler(shaped) == SamplerConfig(temperature=0.7, top_p=0.9, top_k=20)
    assert gen._proposal_sampler(shaped, min_p=True).min_p == 0.1  # a drafter that reads it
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


# --------------------------------------------------------------- DFlash2 block draft


def _make_stub_block_drafter(draft_logits_row: tuple[float, ...], *, block_size: int = 4):
    """Lightweight CPU stub for ``generate_block_draft`` with constant target/draft rows."""
    draft_row = mx.array(draft_logits_row, dtype=mx.float32)

    class _StubRing:
        bounded = True
        window = 16
        capacity = 16
        start = 0
        end = 0
        dtype = mx.float32

    class _StubDrafterRt:
        spec = SimpleNamespace(
            block_size=block_size,
            drafts_per_block=block_size - 1,
            vocab_size=len(draft_logits_row),
            tap_layers=(0,),
            context_window=16,
            layers=(SimpleNamespace(causal=True, window=None),),
            head=ProposalHead.INDEPENDENT,
        )
        quantization_info = None
        _compiled_enabled = False
        _native_enabled = False
        _fused_kernels_enabled = False
        propose_native = 0
        propose_compiled = 0
        propose_eager = 0
        observe_compiled = 0
        producer_identity = "stub-dflash2"

        def _resolve_width(self, candidates):
            return min(int(candidates or len(draft_logits_row)), len(draft_logits_row))

        def new_ring(self, **_kw):
            return _StubRing()

        def observe(self, ring, taps, *, position, sync=False):
            ring.end = int(position) + int(taps.shape[0])

        def propose(self, ring, anchor, *, candidates=None, block_size_override=None, **_kw):
            self.propose_eager += 1
            width = int(block_size_override or block_size)
            n_drafts = max(1, width - 1)
            vocab = len(draft_logits_row)
            cand = np.broadcast_to(np.arange(vocab, dtype=np.int64)[None, :], (n_drafts, vocab)).copy()
            row_np = np.asarray(draft_logits_row, dtype=np.float32)
            trans = np.broadcast_to(row_np[None, None, :], (n_drafts, vocab, vocab)).copy()
            return BlockProposal(
                candidates=cand,
                transitions=trans,
                nucleus=True,
                vocab_size=vocab,
            )

    class _StubAdapter:
        is_nemochonk = False
        is_widened = False
        _can_compile_verify = False
        _deferred_gdn_enabled = False
        _has_ssd_ple = False
        hidden_size = 2
        length = 0
        prefill_chunks_total = 1
        prefill_chunks_tap_skipped = 0
        prefill_chunks_logits_dropped = 0
        prefill_tap_rows_captured = 1
        prefill_tap_rows_skipped = 0
        native_verify_rounds = 0
        compiled_verify_rounds = 0
        eager_verify_rounds = 0
        verify_native_rounds = 0
        verify_compiled_rounds = 0
        verify_eager_rounds = 0
        fused_round_rounds = 0
        fused_round_native_rounds = 0
        deferred_gdn_rounds = 0
        _site = None
        _pending_verify_finalize = None
        rope_delta = 0
        prefill_tokens_completed = 1
        text_model = SimpleNamespace()
        cache: list = []

        def __init__(self, target_row: tuple[float, ...]):
            self._row = mx.array(target_row, dtype=mx.float32)

        def prefill(self, prompt_ids, **_kw):
            self.length = len(prompt_ids)
            return self._row, mx.zeros((len(prompt_ids), 2), dtype=mx.float32)

        def verify(self, block, **_kw):
            self.eager_verify_rounds += 1
            self.verify_eager_rounds += 1
            width = len(block)
            logits = mx.broadcast_to(self._row[None, :], (width, int(self._row.shape[-1])))
            taps = mx.zeros((width, 2), dtype=mx.float32)
            return SimpleNamespace(
                logits=logits,
                taps=taps,
                route="eager",
                greedy_ids=None,
                greedy_bad=None,
                read_out=None,
                read_plan=None,
                fused_accept_decision=None,
                fused_accept_ok=None,
            )

        def commit(self, keep, **_kw):
            self.length += int(keep)

        def flush_deferred_gdn(self):
            pass

        def finalize_pending_verify(self):
            pass

        def receipt_summary(self):
            return {}

    return _StubDrafterRt(), _StubAdapter


def test_block_drafter_request_lane_active_admits_penalties(monkeypatch) -> None:
    monkeypatch.setattr(gen, "_block_drafter_requested", lambda *a, **k: True)
    monkeypatch.setattr("mtplx.block_draft.resolve_block_drafter_path", lambda *a, **k: "/fake")
    rt = SimpleNamespace(tokenizer=None)
    assert (
        gen.block_drafter_request_lane_active(
            rt,
            sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5),
        )
        is True
    )
    assert (
        gen.block_drafter_request_lane_active(
            rt,
            sampler=SamplerConfig(
                temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5, frequency_penalty=0.25
            ),
        )
        is True
    )


@pytest.mark.parametrize("draft_tok", [1, 2], ids=["draft-raw-argmax", "draft-other"])
@pytest.mark.parametrize(
    "presence,frequency",
    [(0.0, 0.0), (0.5, 0.0), (0.0, 0.3), (1.5, 0.25)],
    ids=["control", "presence-0.5", "frequency-0.3", "both"],
)
def test_dflash2_t0_penalties_match_exact_oracle(
    monkeypatch, draft_tok: int, presence: float, frequency: float
) -> None:
    draft_logits = [0.0, 0.0, 0.0, 0.0]
    draft_logits[draft_tok] = 2.0
    drafter_rt, adapter_cls = _make_stub_block_drafter(tuple(draft_logits), block_size=4)
    adapter = adapter_cls(_E2E_ROW)
    monkeypatch.setattr(bd_serve, "BlockDraftTargetAdapter", lambda *a, **k: adapter)
    rt = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda toks, **_: "".join(str(t) for t in toks)))
    res = bd_serve.generate_block_draft(
        rt,
        [0],
        drafter_rt=drafter_rt,
        max_tokens=_E2E_MAX_TOKENS,
        sampler=SamplerConfig(
            temperature=0.0,
            top_p=1.0,
            top_k=20,
            presence_penalty=presence,
            frequency_penalty=frequency,
        ),
        seed=0,
        stop_token_ids=set(),
    )
    want = _e2e_oracle(presence, frequency)
    if presence or frequency:
        assert want != [1] * _E2E_MAX_TOKENS
    assert list(res.tokens) == want
    assert res.rounds > 0


def test_dflash2_sampled_penalties_output_law_matches_penalized_target(monkeypatch) -> None:
    # Unpenalized DFlash2 draft proposal + exact penalized target verify must
    # reproduce the exact float64 penalized target sequence distribution (Class B).
    drafter_rt, adapter_cls = _make_stub_block_drafter((0.0, 1.2, 0.4, 0.1), block_size=4)
    rt = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda toks, **_: "".join(str(t) for t in toks)))
    n = 600
    counts: Counter = Counter()
    total_rounds = 0
    for seed in range(n):
        adapter = adapter_cls(_E2E_ROW)
        monkeypatch.setattr(bd_serve, "BlockDraftTargetAdapter", lambda *a, **k: adapter)
        res = bd_serve.generate_block_draft(
            rt,
            [0],
            drafter_rt=drafter_rt,
            max_tokens=_T_TOKENS,
            sampler=_T_SAMPLER,
            seed=seed,
            stop_token_ids=set(),
        )
        counts[tuple(res.tokens)] += 1
        total_rounds += int(res.rounds)
    assert total_rounds > 0
    unpenalized = SamplerConfig(temperature=0.8, top_p=1.0, top_k=4)
    stat, dof = _chi_square(counts, _sequence_law(_T_SAMPLER), n)
    assert stat < 3 * dof, (stat, dof)
    stat_unpen, dof_unpen = _chi_square(counts, _sequence_law(unpenalized), n)
    assert stat_unpen > 10 * dof_unpen, (stat_unpen, dof_unpen)


def _accept(block, q_ids, q_probs, logits, rng, *, sampler, committed):
    # One round's check outside its compiled step, as the loop calls it.
    return bd_serve._accept_rows(
        block, q_ids, q_probs, logits, sampler_law.laws([sampler]),
        sampler_law.Shape(sampler, [], int(logits.shape[-1])).told(committed), rng)


def test_dflash2_fused_round_3d_logits_penalized_accept() -> None:
    # Exercises the 3D (1, width, vocab) logits shape returned by fused_round_sampled
    # for both top_k=0 and top_k>0 paths.
    row = mx.array(_E2E_ROW, dtype=mx.float32)
    logits_3d = mx.broadcast_to(row[None, None, :], (1, 4, 4))
    q_ids = mx.broadcast_to(mx.arange(4)[None], (3, 4))
    q_probs = mx.broadcast_to(mx.array([0.1, 0.5, 0.3, 0.1])[None], (3, 4))
    # Greedy with token 1 already emitted: presence=0.5 moves argmax from 1 (1.0-0.5=0.5) to 2 (0.75).
    out_g = _accept([1, 1, 1, 1], q_ids, q_probs, logits_3d, np.random.default_rng(0), committed=[1],
                    sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=20, presence_penalty=0.5))
    assert out_g.accepted == 0 and out_g.next_token == 2
    # Sampled top_k=0 path runs cleanly without error.
    out_s = _accept([1, 2, 3, 0], q_ids, q_probs, logits_3d, np.random.default_rng(7), committed=[1],
                    sampler=SamplerConfig(temperature=0.8, top_p=1.0, top_k=0, presence_penalty=1.5, frequency_penalty=0.25))
    assert 0 <= out_s.accepted <= 3 and 0 <= out_s.next_token < 4


def test_dflash2_top_k_zero_penalized_support_parity_bf16_and_fp16(monkeypatch) -> None:
    """P1 #789: sampled top_k <= 0 in DFlash2 verify, bonus, and steered draw
    must widen raw BF16/FP16 logits to FP32/FP64 before subtracting penalties
    and any steering overlay, matching serial AR and MTP support bit-for-bit."""
    from mtplx import block_draft
    from mtplx.sampling import distribution_from_logits
    from mtplx.server.openai import _generation_params
    from tests.test_penalty_request_wiring import _params_state
    from tests.tiny_mtpk import tiny_mtpk_runtime

    one_word, certain = mx.array([[0]]), mx.array([[1.0]])  # a draft nothing was drawn for
    cases = [
        (mx.bfloat16, 14.9375, 0.1, 1.0),
        (mx.float16, 14.7578125, 0.3, 0.9498929463217098),
        (mx.float32, 14.9375, 0.1, 1.0),
    ]
    for dt, low, pen, expected_p0 in cases:
        raw = (18.0, low, -1.0, -2.0)
        row = mx.array(raw, dtype=dt)
        for pp, fp in ((pen, 0.0), (0.0, pen)):
            _, cfg, _ = _generation_params(
                _params_state(),
                prompt_token_count=1,
                max_tokens=64,
                temperature=1.0,
                top_k=0,
                top_p=0.95,
                presence_penalty=pp,
                frequency_penalty=fp,
            )
            assert cfg.top_k == 0 and (cfg.presence_penalty, cfg.frequency_penalty) == (pp, fp)
            serial_dist = gen._distribution_from_mlx_logits(row, cfg, token_counts={0: 1}).to_dense()
            assert abs(float(serial_dist[0]) - expected_p0) <= 1e-8

            # The check's own row is the serial distribution, in 32 bits, and keeps the same words. Both
            # shapes of a round's scores are read.
            law = sampler_law.laws([cfg])
            shape = sampler_law.Shape(cfg, [], 4).told([0])
            check = np.asarray(sampler_law.probabilities(mx.stack([row, row]), mx.array([[0, 0]]), law, shape))
            assert np.abs(check[0] - serial_dist).max() <= 1e-6
            assert ((check[0] > 0) == (serial_dist > 0)).all()
            for logits in (mx.stack([row, row]), mx.stack([row, row])[None]):
                stood = [_accept([0, 0], one_word, certain, logits, np.random.default_rng(seed),
                                 sampler=cfg, committed=[0]).accepted for seed in range(120)]
                assert set(stood) == ({1} if expected_p0 == 1.0 else {0, 1})

            # Bonus row (position after accepted draft 0) must also apply penalties after widening.
            lead_row = mx.array((20.0, -5.0, -5.0, -5.0), dtype=dt)
            bonus_logits = mx.stack([lead_row, row])
            bonus_seen = {
                _accept([1, 0], one_word, certain, bonus_logits, np.random.default_rng(seed),
                        sampler=cfg, committed=[]).next_token
                for seed in range(120)
            }
            if expected_p0 == 1.0:
                assert bonus_seen == {0}
            else:
                assert 1 in bonus_seen and bonus_seen <= {0, 1}

            # Steered draw (with and without penalty_overlay) must match serial dense distribution exactly.
            for overlay in (None, {2: 1.0e4}):
                want_steered = distribution_from_logits(
                    np.asarray(row.astype(mx.float32), dtype=np.float64),
                    cfg,
                    token_counts={0: 1},
                    penalty_overlay=overlay,
                )
                serial_steered = gen._distribution_from_mlx_logits(
                    row, cfg, token_counts={0: 1}, penalty_overlay=overlay
                )
                assert np.allclose(serial_steered.to_dense(), want_steered, atol=1e-12, rtol=0.0)
                steered_seen = {
                    sampler_law.draw_word(row, law, shape, np.random.default_rng(seed).random(), overlay) for seed in range(120)
                }
                if expected_p0 == 1.0:
                    assert steered_seen == {0}
                else:
                    assert 1 in steered_seen and steered_seen <= {0, 1}

            # End-to-end BF16 parity on seed 6: AR == MTP == block == [0, 0].
            if dt == mx.bfloat16:
                rt, model = tiny_mtpk_runtime(mtp_token=0)
                model._logits = lambda n, r=row: mx.broadcast_to(r[None, None], (1, n, 4))
                kw = dict(max_tokens=2, seed=6, sampler=cfg, stop_token_ids=set())
                spec = dict(
                    speculative_depth=3,
                    mtp_history_policy="committed",
                    verify_strategy="capture_commit",
                )
                ar = gen.generate_ar(rt, [3], **kw)
                mtp = gen.generate_mtpk(rt, [3], speculation_mode="mtp", **spec, **kw)
                drafter, adapter_cls = _make_stub_block_drafter(
                    (12.0, -10.0, -10.0, -10.0), block_size=4
                )
                ad = adapter_cls(raw)
                ad._row = row
                with monkeypatch.context() as m:
                    m.setattr(bd_serve, "BlockDraftTargetAdapter", lambda *a, **k: ad)
                    m.setattr(
                        block_draft, "resolve_block_drafter_path", lambda *a, **k: "/fake/drafter"
                    )
                    m.setattr(
                        block_draft, "load_or_cached_block_drafter", lambda *a, **k: drafter
                    )
                    block = gen.generate_mtpk(
                        rt, [3], speculation_mode="block-drafter", **spec, **kw
                    )
                assert ar.tokens == mtp.tokens == block.tokens == [0, 0]


@pytest.mark.parametrize("top_k", [0, 20])
def test_a_penalized_check_reads_no_full_row_on_the_cpu(monkeypatch, top_k: int) -> None:
    # Nano's vocabulary and sampler, one word already said, two right drafts: the
    # check and its bonus word used to copy three full rows into NumPy, and no
    # fallback counter showed it.
    from mtplx import sampling

    def no_full_rows(logits, *args, **kwargs):
        raise AssertionError(f"a row of {len(logits)} scores was sampled on the CPU")

    class NoRows:  # NumPy sees nothing larger than a decision
        def __getattr__(self, name):
            return getattr(np, name)

        @staticmethod
        def asarray(value, *args, **kwargs):
            assert np.size(value) < 100, f"{np.size(value)} numbers were copied to the CPU"
            return np.asarray(value, *args, **kwargs)

    monkeypatch.setattr(sampling, "softmax", no_full_rows)
    monkeypatch.setattr(gen, "dense_distribution_from_logits", no_full_rows)
    vocab = 262_144
    row = mx.full((vocab,), -12.0, dtype=mx.bfloat16)
    row[0], row[1] = 0.0, -3.0
    before = gen.host_dense_distribution_fallback_count()
    sampler = SamplerConfig(temperature=1.0, top_p=1.0, top_k=top_k, min_p=0.005, presence_penalty=0.1)
    law, shape = sampler_law.laws([sampler]), sampler_law.Shape(sampler, [], vocab).told([0])
    rows, rng = mx.stack([row] * 3), np.random.default_rng(7)
    monkeypatch.setattr(bd_serve, "np", NoRows())
    seen = [bd_serve._accept_rows([0, 0, 0], mx.array([[0], [0]]), mx.ones((2, 1)), rows, law, shape, rng) for _ in range(300)]
    assert gen.host_dense_distribution_fallback_count() == before
    want = 1.0 / (1.0 + np.exp(-3.0 + 0.1))  # each draft stands with this chance
    both = sum(out.accepted == 2 for out in seen) / len(seen)
    assert abs(both - want**2) < 4 * (want**2 * (1 - want**2) / len(seen)) ** 0.5
    assert {out.next_token for out in seen} <= {0, 1}
