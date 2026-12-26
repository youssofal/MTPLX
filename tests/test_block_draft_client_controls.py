"""Drafting goes on under a client's min_p, logit_bias and repetition_penalty, by the block drafter and by a model's own heads.

The proposal is unshaped; each checked row has the law of plain decoding (``ClientControlledDraw``),
so the answers follow the same odds.
"""

from __future__ import annotations

from collections import Counter
from itertools import product
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx import copied_rounds, generation as gen
from mtplx.block_draft import serve_loop as bd_serve
from mtplx.sampling import SamplerConfig, SparseDistribution, min_p_filter
from tests import copied_walk
from tests.test_penalty_native_draft import _E2E_ROW, _T_TOKENS, _chi_square, _make_stub_block_drafter

PROMPT = [1]
SHAPE = dict(temperature=0.8, top_p=1.0, top_k=4)
CASES = {
    "min_p": dict(min_p=0.55),
    "min_p without a top-k": dict(min_p=0.55, top_k=0),
    "logit_bias": dict(logit_bias=((0, 1.5), (2, -2.0))),
    "repetition_penalty": dict(repetition_penalty=1.9),
    "everything without a top-k": dict(min_p=0.3, logit_bias=((3, 1.2),), repetition_penalty=1.4, presence_penalty=0.6, top_p=0.9, top_k=0),
    "everything": dict(min_p=0.3, logit_bias=((3, 1.2),), repetition_penalty=1.4, presence_penalty=0.6, frequency_penalty=0.2),
}


def _plain_law(sampler: SamplerConfig, answer: tuple[int, ...]) -> np.ndarray:
    """The next token's law in plain decoding, by plain decoding's own functions."""
    draw = gen.ClientControlledDraw(sampler, PROMPT)
    for token in answer:
        draw.observe(token)
    row = draw.logits(mx.array(_E2E_ROW, dtype=mx.float32))
    probs = min_p_filter(
        gen._distribution_from_mlx_logits(row, sampler, token_counts=Counter(answer)), sampler.min_p
    )
    return probs.to_dense() if isinstance(probs, SparseDistribution) else np.asarray(probs)


def _law(sampler: SamplerConfig) -> dict[tuple[int, ...], float]:
    return {
        seq: float(np.prod([_plain_law(sampler, seq[:i])[seq[i]] for i in range(_T_TOKENS)]))
        for seq in product(range(4), repeat=_T_TOKENS)
    }


def _draft(monkeypatch, sampler: SamplerConfig, *, seed: int, tokens: int, row=(0.0, 1.2, 0.4, 0.1)):
    drafter_rt, adapter_cls = _make_stub_block_drafter(row, block_size=4)
    monkeypatch.setattr(bd_serve, "BlockDraftTargetAdapter", lambda *a, **k: adapter_cls(_E2E_ROW))
    rt = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda toks, **_: "".join(map(str, toks))))
    return bd_serve.generate_block_draft(
        rt, list(PROMPT), drafter_rt=drafter_rt, max_tokens=tokens, sampler=sampler, seed=seed, stop_token_ids=set()
    )


@pytest.mark.parametrize("name", CASES)
def test_sampled_answers_follow_the_law_of_plain_decoding(monkeypatch, name: str) -> None:
    sampler, n, rounds = SamplerConfig(**{**SHAPE, **CASES[name]}), 600, 0
    counts: Counter = Counter()
    for seed in range(n):
        out = _draft(monkeypatch, sampler, seed=seed, tokens=_T_TOKENS)
        counts[tuple(out.tokens)] += 1
        rounds += int(out.rounds)
    assert rounds > 0
    stat, dof = _chi_square(counts, _law(sampler), n)
    assert stat < 3 * dof, (stat, dof)
    # The test can see a control that is dropped.
    stat, dof = _chi_square(counts, _law(SamplerConfig(**SHAPE)), n)
    assert stat > 5 * dof, (stat, dof)


@pytest.mark.parametrize("name", CASES)
def test_greedy_answers_are_plain_decodings(monkeypatch, name: str) -> None:
    sampler = SamplerConfig(**{**SHAPE, **CASES[name], "temperature": 0.0})
    want: list[int] = []
    draw = gen.ClientControlledDraw(sampler, PROMPT)
    for _ in range(12):
        want.append(
            draw.draw(mx.array(_E2E_ROW, dtype=mx.float32), np.random.default_rng(0), token_counts=Counter(want))
        )
    for row in ((0.0, 1.2, 0.4, 0.1), (2.0, 0.0, 0.0, 0.0)):  # a drafter that is often right, and one that is not
        assert list(_draft(monkeypatch, sampler, seed=0, tokens=12, row=row).tokens) == want


def _own_heads(sampler: SamplerConfig, *, seed: int, tokens: int, drafted: int, strategy: str):
    from tests.tiny_mtpk import tiny_mtpk_runtime

    rt, model = tiny_mtpk_runtime(mtp_token=drafted)
    row = mx.array(_E2E_ROW, dtype=mx.float32)
    model._logits = lambda n: mx.broadcast_to(row[None, None], (1, n, 4))
    return gen.generate_mtpk(
        rt, list(PROMPT), max_tokens=tokens, sampler=sampler, seed=seed, stop_token_ids=set(), speculation_mode="mtp",
        speculative_depth=3, mtp_history_policy="committed", verify_strategy=strategy,
    )


@pytest.mark.parametrize("name, strategy", list(zip(CASES, ["capture_commit", "batched"] * len(CASES))))
def test_answers_drafted_by_the_models_own_heads_follow_the_same_law(monkeypatch, name: str, strategy: str) -> None:
    monkeypatch.setattr(gen, "generate_ar", lambda *a, **k: pytest.fail("decoded word by word"))
    sampler, n, stood = SamplerConfig(**{**SHAPE, **CASES[name]}), 300, 0
    counts: Counter = Counter()
    for seed in range(n):
        out = _own_heads(sampler, seed=seed, tokens=_T_TOKENS, drafted=seed % 4, strategy=strategy)
        counts[tuple(out.tokens)] += 1
        stood += sum(out.stats.accepted_by_depth)
    assert stood > 0
    stat, dof = _chi_square(counts, _law(sampler), n)
    assert stat < 3 * dof, (stat, dof)

    greedy, want = SamplerConfig(**{**SHAPE, **CASES[name], "temperature": 0.0}), []
    draw = gen.ClientControlledDraw(greedy, PROMPT)
    for _ in range(12):
        want.append(draw.draw(mx.array(_E2E_ROW, dtype=mx.float32), np.random.default_rng(0), token_counts=Counter(want)))
    for drafted in (0, 1):
        assert _own_heads(greedy, seed=0, tokens=12, drafted=drafted, strategy=strategy).tokens == want


@pytest.mark.parametrize("name, strategy", [("min_p", "capture_commit"), ("everything", "capture_commit"), ("everything without a top-k", "batched")])
def test_copied_words_follow_the_same_law(monkeypatch, name: str, strategy: str) -> None:
    """Whatever the text offers, likely or not, the words come as often as the settings say."""
    if copied_rounds.rounds(SimpleNamespace(tokenizer=None), PROMPT, {4: 1.0}) is None:
        pytest.skip("the engine's file is not built")
    monkeypatch.setattr(copied_rounds, "ladder", lambda *_, **__: {2: 1.0, 3: 1.0})
    sampler, n, copied = SamplerConfig(**{**SHAPE, **CASES[name]}), 300, 0
    counts: Counter = Counter()
    for seed in range(n):
        copied_walk.offer(monkeypatch, lambda words: [(seed + i) % 4 for i in range(words)])
        out = _own_heads(sampler, seed=seed, tokens=_T_TOKENS, drafted=0, strategy=strategy)
        counts[tuple(out.tokens)] += 1
        copied += out.stats.context_copy_rounds
    assert copied >= n
    stat, dof = _chi_square(counts, _law(sampler), n)
    assert stat < 3 * dof, (stat, dof)


def test_the_server_keeps_drafting_with_a_clients_controls_but_on_gemma() -> None:
    from mtplx.server.openai import _controls_need_plain_decoding as plain

    controls = {"min_p": 0.05}
    for backend, block, needs in ((None, False, False), ("nemochonk", False, False), ("gemma4_assistant", False, True), (None, True, False)):
        rt = SimpleNamespace(backend_id=backend, model=None, config={"model_type": "qwen4_moe"}, model_path=None)
        assert plain(SimpleNamespace(runtime=rt, block_drafter_active=block), controls) is needs
        assert plain(SimpleNamespace(runtime=rt, block_drafter_active=block), None) is False


def test_a_server_wide_min_p_holds_for_a_client_that_sends_none(monkeypatch) -> None:
    # ``mtplx serve --min-p 0.05``: the first word obeyed, then the model's own heads
    # drafted words the cutoff forbids, because only a min_p in the request was looked at.
    monkeypatch.setenv("MTPLX_BATCH_TARGET_ARRAYS", "1")  # the reader Qwen launches use
    from mtplx.server.openai import _generation_params
    from tests.test_penalty_request_wiring import _params_state
    from tests.tiny_mtpk import tiny_mtpk_runtime

    forbidden = 1  # drafted every time, and 4.5 % as likely as the best word
    row = mx.array((0.0, -3.1, -20.0, -20.0), dtype=mx.float32)

    def drawn(client: dict | None) -> set[int]:
        _, sampler, _ = _generation_params(
            _params_state(min_p=0.05, temperature=1.0, top_p=1.0),
            prompt_token_count=1,
            max_tokens=8,
            temperature=None,
            top_p=None,
            top_k=None,
            client_controls=client,
        )
        seen: set[int] = set()
        for seed in range(40):
            rt, model = tiny_mtpk_runtime(mtp_token=forbidden)
            model._logits = lambda n: mx.broadcast_to(row[None, None], (1, n, 4))
            out = gen.generate_mtpk(
                rt, [3], max_tokens=8, sampler=sampler, seed=seed, stop_token_ids=set(), speculation_mode="mtp",
                speculative_depth=3, mtp_history_policy="committed", verify_strategy="capture_commit",
            )
            seen |= {int(t) for t in out.tokens}
        return seen

    assert drawn(None) == {0}
    assert drawn({"min_p": 0.0}) == {0, forbidden}  # a client's own zero wins, and the test can see it
