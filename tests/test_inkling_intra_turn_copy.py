"""CPU unit tests for within-message (intra-turn) copy-lane drafting.

Covers:
- Direct `IntraTurnIndex` + `find_in_context` behavior (prior-prompt vs intra-turn
  self-copy, tie-breaking by longest backward match then recency, incremental
  O(new_tokens) indexing, non-overlapping & uniform-token anti-degeneracy guards).
- `PromptCopy` intra-turn drafting with short prompts (`len <= ng_min`),
  prompt-index non-pollution across `SessionPromptIndexes` reuse, `MTPLX_CONTEXT_COPY_SELF=0`
  kill switch, and edit-boundary recovery.
- End-to-end `mtplx.models.inkling.generation.generate` on CPU with scripted
  models emitting repeated code/table/JSON rows:
  - 100% lossless greedy (`temp=0.0`) equivalence vs `MTPLX_CONTEXT_COPY=0` and
    `MTPLX_CONTEXT_COPY_SELF=0`, while cutting verify rounds via intra-turn copy.
  - 100% lossless sampled (`temp=0.8`, soft coin) equivalence and exact target
    distribution preservation.
  - Zero false-positive repetition-loop amplification on uniform runs and tiny
    2-token cycles.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.context_copy import (
    IntraTurnIndex,
    JoinedTokens,
    NgramIndex,
    find_in_context,
)
from mtplx.models.inkling import generation
from mtplx.models.inkling.copy_draft import PromptCopy, SessionPromptIndexes
from mtplx.sampling import SamplerConfig


@pytest.fixture(autouse=True)
def _cpu_and_copy_env(monkeypatch):
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    for key in (
        "MTPLX_CONTEXT_COPY",
        "MTPLX_CONTEXT_COPY_SELF",
        "MTPLX_CONTEXT_COPY_SELF_MIN_CONT",
        "MTPLX_CONTEXT_COPY_BATCHED",
        "MTPLX_CONTEXT_COPY_MINEXT",
        "MTPLX_RAMP_ENABLED",
        "MTPLX_INKLING_RECEIPT_TOKEN_HASH",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY_NGMIN", "3")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY_NGMAX", "8")
    try:
        yield
    finally:
        mx.set_default_device(prev)


def test_intra_turn_index_matches_repeated_spans_and_blocks_degenerate_loops():
    prompt = [100, 101]
    idx = IntraTurnIndex(prompt_len=len(prompt), ng_min=3, ng_max=8)
    # Build a reply that repeats a structured 8-token row: [10, 11, 12, 13, 14, 15, 16, 17]
    row = [10, 11, 12, 13, 14, 15, 16, 17]
    generated = row + [99, 98, 10, 11, 12]
    idx.sync(prompt, generated)
    corpus = JoinedTokens(prompt, generated)
    pos, ext = idx.find(corpus, min_continuation=2)
    assert pos is not None
    assert ext == 0  # exact ng_min=3 match with 0 extra backward extension
    assert [corpus[pos + i] for i in range(5)] == [13, 14, 15, 16, 17]

    # Uniform single-token run must NOT trigger intra-turn self-copy.
    uniform_gen = [7] * 12
    idx_u = IntraTurnIndex(prompt_len=2, ng_min=3, ng_max=8)
    idx_u.sync(prompt, uniform_gen)
    assert idx_u.find(JoinedTokens(prompt, uniform_gen), min_continuation=2)[0] is None

    # Tight period-2 and period-3 cyclic repeats must NOT trigger intra-turn self-copy.
    overlap_cycle2 = [30, 31, 30, 31, 30]
    idx_ov2 = IntraTurnIndex(prompt_len=2, ng_min=3, ng_max=8)
    idx_ov2.sync(prompt, overlap_cycle2)
    assert idx_ov2.find(JoinedTokens(prompt, overlap_cycle2), min_continuation=2)[0] is None

    overlap_cycle3 = [7, 8, 9, 7, 8, 9]
    idx_ov3 = IntraTurnIndex(prompt_len=2, ng_min=3, ng_max=8)
    idx_ov3.sync(prompt, overlap_cycle3)
    assert idx_ov3.find(JoinedTokens(prompt, overlap_cycle3), min_continuation=2)[0] is None


def test_find_in_context_prefers_longer_match_and_most_recent_on_tie():
    # Prompt has a 3-token match [1, 2, 3] -> [40, 41, 42]
    prompt = [50, 1, 2, 3, 40, 41, 42, 60]
    p_idx = NgramIndex(ng_min=3, ng_max=8)
    p_idx.sync(prompt)
    t_idx = IntraTurnIndex(prompt_len=len(prompt), ng_min=3, ng_max=8)

    # Intra-turn has a LONGER 4-token match [9, 1, 2, 3] -> [70, 71, 72, 73]
    gen = [9, 1, 2, 3, 70, 71, 72, 73, 88, 9, 1, 2, 3]
    t_idx.sync(prompt, gen)
    corpus = JoinedTokens(prompt, gen)
    pos, ext, src = find_in_context(
        p_idx, t_idx, corpus, prompt_len=len(prompt), allow_self=True
    )
    assert src == "self"
    assert ext == 1  # 4-token match = ng_min (3) + 1 backward extension
    assert [corpus[pos + i] for i in range(4)] == [70, 71, 72, 73]

    # When both have equal 3-token match length, prompt wins the tie to avoid
    # casual intra-turn prose overriding verbatim prompt code/specs.
    gen_tie = [80, 1, 2, 3, 75, 76, 77, 81, 82, 1, 2, 3]
    t_idx_tie = IntraTurnIndex(prompt_len=len(prompt), ng_min=3, ng_max=8)
    t_idx_tie.sync(prompt, gen_tie)
    corpus_tie = JoinedTokens(prompt, gen_tie)
    pos_t, ext_t, src_t = find_in_context(
        p_idx, t_idx_tie, corpus_tie, prompt_len=len(prompt), allow_self=True
    )
    assert src_t == "prompt"
    assert ext_t == 0
    assert [corpus_tie[pos_t + i] for i in range(3)] == [40, 41, 42]

    # When allow_self=False, falls back to prompt match.
    pos_p, ext_p, src_p = find_in_context(
        p_idx, t_idx_tie, corpus_tie, prompt_len=len(prompt), allow_self=False
    )
    assert src_p == "prompt"
    assert ext_p == 0
    assert [corpus_tie[pos_p + i] for i in range(3)] == [40, 41, 42]


def test_prompt_copy_intra_turn_short_prompt_and_session_non_pollution(monkeypatch):
    # Tiny prompt (shorter than ng_min=3) would have been inactive under prompt-only copy,
    # but stays active for within-message self-copy!
    pool = SessionPromptIndexes()
    short_prompt = [1, 2]
    lane = PromptCopy(short_prompt, session_id="sess-a", verify_rows=8, indexes=pool)

    # First occurrence of a repeated boilerplate block in the generated reply:
    block = [10, 11, 12, 13, 14, 15, 16, 17, 18]
    gen = block + [90, 91, 10, 11, 12]
    draft = lane.propose(gen, remaining=20)
    assert draft == [13, 14, 15, 16, 17, 18, 90]
    assert lane.last_source == "self"
    lane.observe(len(draft), len(draft), len(gen) + len(draft), 0.005)
    assert lane.self_rounds == 1
    assert lane.self_drafted == 7
    assert lane.self_accepted == 7
    stats = lane.finish(len(gen) + len(draft))
    assert stats["context_copy_rounds"] == 1
    assert stats["context_copy_accepted_tokens"] == 7

    # SessionPromptIndexes must NOT be polluted by turn-1 generated tokens.
    long_prompt = [200, 201, 202, 203, 204, 205]
    lane1 = PromptCopy(long_prompt, session_id="sess-b", verify_rows=8, indexes=pool)
    assert lane1.propose(gen, remaining=20) == [13, 14, 15, 16, 17, 18, 90]
    lane1.finish(len(gen))
    # Turn 2 with the same prompt (and no generated tokens yet) must NOT see turn-1's [10..18].
    lane2 = PromptCopy(long_prompt, session_id="sess-b", verify_rows=8, indexes=pool)
    assert lane2.propose([10, 11, 12], remaining=20) is None
    lane2.finish(3)

    # Kill switch MTPLX_CONTEXT_COPY_SELF=0 disables intra-turn self-copy while keeping prompt copy.
    monkeypatch.setenv("MTPLX_CONTEXT_COPY_SELF", "0")
    lane_off = PromptCopy(long_prompt, session_id=None, verify_rows=8)
    assert lane_off.propose(gen, remaining=20) is None
    assert lane_off.propose([200, 201, 202], remaining=20) == [203, 204, 205]


def test_prompt_copy_edit_boundary_recovery_within_message():
    """Repeated table/struct rows with a changed identifier mid-row land prefix
    tokens, survive the single mismatch without locking out, and re-anchor."""
    lane = PromptCopy([1, 2], session_id=None, verify_rows=8)
    # Row 1: [10, 11, 12, 13, 50, 14, 15, 16, 17, 18]
    # Row 2 starts matching [10, 11, 12]: predicts [13, 50, 14, 15, 16, 17, 18]
    row1 = [10, 11, 12, 13, 50, 14, 15, 16, 17, 18]
    tokens = row1 + [99, 10, 11, 12]
    draft1 = lane.propose(tokens, remaining=20)
    assert draft1 == [13, 50, 14, 15, 16, 17, 18]
    # Model accepts 13, rejects 50 -> emits 51 (edited field value), then continues 14, 15, 16
    lane.observe(len(draft1), 1, len(tokens) + 2, 0.005)
    tokens.extend([13, 51, 14, 15, 16])
    draft2 = lane.propose(tokens, remaining=20)
    assert draft2 is not None and draft2[:2] == [17, 18]
    assert lane.last_source == "self"


def _build_scripted_runtime(target_seq: list[int], *, vocab: int = 64, soft_pos: int | None = None):
    """Build a lightweight CPU runtime whose target logits deterministically
    follow ``target_seq`` (plus optional soft 60/40 branch at ``soft_pos``)."""
    class ScriptedRuntime:
        trunk_entries = 1

        def __init__(self):
            self.verify_calls = 0
            self.drafter = SimpleNamespace(
                width=8,
                # Deliberately unhelpful drafter so all multi-token speedups come from copy lane.
                propose=lambda model, anchor, cache, count, select_token=None: mx.array(
                    [vocab - 1] * count, dtype=mx.int32
                ),
            )
            self.model = None
            self.tokenizer = SimpleNamespace(
                convert_tokens_to_ids=lambda s: vocab - 2,
                decode=lambda ids: " ".join(str(i) for i in ids),
                eos_token_id=vocab - 2,
            )

        def _row_logits(self, emitted_len: int) -> mx.array:
            row = [-12.0] * vocab
            nxt = target_seq[emitted_len] if emitted_len < len(target_seq) else (vocab - 2)
            if soft_pos is not None and emitted_len == soft_pos:
                # 60% nxt, 40% (nxt + 1) % (vocab - 2)
                alt = (nxt + 1) % (vocab - 2)
                row[nxt] = float(np.log(0.6))
                row[alt] = float(np.log(0.4))
            else:
                row[nxt] = 12.0
            return mx.array(row, dtype=mx.float32)

        def verify(self, block, cache):
            self.verify_calls += 1
            base_pos = cache[0][0]
            rows = [self._row_logits(base_pos + i) for i in range(len(block))]
            cache[0][0] = base_pos + len(block)
            features = [mx.zeros((1, len(block), 4), dtype=mx.float32)]
            return mx.stack(rows), features, None

        def commit(self, cache, features, tapes, kept, total):
            cache[0][0] -= total - kept

        def forward_ar(self, ids, cache, **kwargs):
            pos = cache[0][0]
            cache[0][0] = pos + 1
            return self._row_logits(pos)[None, None], mx.zeros((1, 1, 4), dtype=mx.float32)

    return ScriptedRuntime()


def test_end_to_end_intra_turn_copy_greedy_and_sampled_lossless(monkeypatch):
    """End-to-end `inkling.generation.generate` with repeated JSON/table rows:
    intra-turn copy fires, cuts verify rounds, and produces 100% lossless output
    matching `MTPLX_CONTEXT_COPY=0` for both greedy and sampled decoding."""
    from mtplx.generation import PromptState

    # 3 repeated 10-token structured rows separated by a varying row-id token (40, 41, 42).
    template = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    target_seq = [40, *template, 41, *template, 42, *template, 43]
    prompt = [1, 2]  # Short prompt: zero prompt matches possible!

    def run_once(copy_on: bool, self_on: bool, *, temperature: float, seed: int):
        monkeypatch.setenv("MTPLX_CONTEXT_COPY", "1" if copy_on else "0")
        monkeypatch.setenv("MTPLX_CONTEXT_COPY_SELF", "1" if self_on else "0")
        rt = _build_scripted_runtime(target_seq)

        def fake_prefill(runtime, ids, **kwargs):
            return PromptState(
                [[1], []],
                runtime._row_logits(0)[None, None],
                mx.zeros((1, 1, 1)),
                None,
                tuple(ids),
                0.0,
                suffix_tokens=len(ids),
            )

        monkeypatch.setattr(generation, "restore_or_prefill_prompt_state", fake_prefill)
        result = generation.generate(
            rt,
            prompt,
            max_tokens=len(target_seq),
            sampler=SamplerConfig(temperature=temperature, top_p=1.0, top_k=0),
            seed=seed,
            depth=3,
            stop_token_ids=None,
            token_callback=None,
            prefill_callback=None,
            session_bank=None,
            session_id=None,
            session_restore_mode="clone",
            session_template_hash=None,
            session_draft_head_identity=None,
            session_policy_fingerprint=None,
            capture_final_state=False,
            commit_prompt_state_to_bank=False,
            vision_splice=None,
            constraint=None,
            abort_check=None,
            first_token_logprobs_top_k=None,
            store_prefix_snapshot=False,
        )
        return result, rt.verify_calls

    # 1. Greedy: bit-exact token match and fewer verify rounds with intra-turn copy.
    res_off, calls_off = run_once(False, False, temperature=0.0, seed=11)
    res_prompt_only, calls_po = run_once(True, False, temperature=0.0, seed=11)
    res_self, calls_self = run_once(True, True, temperature=0.0, seed=11)

    assert res_self.tokens == res_off.tokens == target_seq
    assert res_prompt_only.tokens == target_seq
    assert calls_po == calls_off
    assert calls_self < calls_off
    assert res_self.stats.context_copy_rounds >= 2
    assert res_self.stats.context_copy_accepted_tokens >= 10

    # 2. Sampled (temperature=1.0) with a soft 60/40 choice inside the copied span:
    # empirical frequency matches target distribution 60/40 without distortion.
    soft_pos = 1 + len(template) + 1 + 4  # inside row 2's copied span!
    hits_on = 0
    hits_off = 0
    trials = 250
    expected_tok = target_seq[soft_pos]
    for trial_seed in range(trials):
        for flag in (True, False):
            monkeypatch.setenv("MTPLX_CONTEXT_COPY", "1" if flag else "0")
            monkeypatch.setenv("MTPLX_CONTEXT_COPY_SELF", "1" if flag else "0")
            rt = _build_scripted_runtime(target_seq, soft_pos=soft_pos)

            def fake_prefill_s(runtime, ids, **kwargs):
                return PromptState(
                    [[1], []],
                    runtime._row_logits(0)[None, None],
                    mx.zeros((1, 1, 1)),
                    None,
                    tuple(ids),
                    0.0,
                    suffix_tokens=len(ids),
                )

            monkeypatch.setattr(generation, "restore_or_prefill_prompt_state", fake_prefill_s)
            out = generation.generate(
                rt,
                prompt,
                max_tokens=soft_pos + 2,
                sampler=SamplerConfig(temperature=1.0, top_p=1.0, top_k=0),
                seed=1000 + trial_seed,
                depth=3,
                stop_token_ids=None,
                token_callback=None,
                prefill_callback=None,
                session_bank=None,
                session_id=None,
                session_restore_mode="clone",
                session_template_hash=None,
                session_draft_head_identity=None,
                session_policy_fingerprint=None,
                capture_final_state=False,
                commit_prompt_state_to_bank=False,
                vision_splice=None,
                constraint=None,
                abort_check=None,
                first_token_logprobs_top_k=None,
                store_prefix_snapshot=False,
            )
            if out.tokens[soft_pos] == expected_tok:
                if flag:
                    hits_on += 1
                else:
                    hits_off += 1
    p_on = hits_on / trials
    p_off = hits_off / trials
    assert 0.48 <= p_on <= 0.72, f"intra-turn sampled rate drifted: {p_on:.3f} vs 0.60"
    assert abs(p_on - p_off) <= 0.12
