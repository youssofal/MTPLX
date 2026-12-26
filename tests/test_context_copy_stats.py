"""Copied rounds as the app and the log count them, and where they must end (#151 follow-up).

Deterministic next-token stub models drive generate_mtpk on CPU:
- a mod-VOCAB cycle whose prompt goes on as the model does (copies that hold),
- a ramp that never repeats anything (nothing to copy),
- a "trap" cycle whose prompt goes on otherwise every time (copies that would break).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.generation import GenerationStats, generate_mtpk
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from mtplx.sampling import SamplerConfig


class _Tokenizer:
    def decode(self, tokens, **_kwargs):
        return "".join(f"<{int(token)}>" for token in tokens)


class _ScriptedModel:
    """Deterministic automaton: after token t the model wants next_map(t)."""

    def __init__(self, vocab: int, next_map):
        self.vocab = vocab
        self.next_map = next_map
        self.mtp = SimpleNamespace(_mtplx_lora_targets=[])

    def make_cache(self):
        return []

    def make_mtp_cache(self):
        return []

    def mtp_update_cache(self, hidden_states, next_token_ids, **_kwargs):
        return hidden_states

    def _logits_for(self, last_tokens: list[int]) -> mx.array:
        rows = []
        for token in last_tokens:
            row = [0.0] * self.vocab
            row[self.next_map(int(token)) % self.vocab] = 10.0
            rows.append(row)
        return mx.array([rows], dtype=mx.float32)

    def __call__(
        self,
        input_ids,
        *,
        cache=None,
        return_hidden: bool = False,
        hidden_variant: str | None = None,
        emit_logits: bool = True,
        logits_keep: int | None = None,
    ):
        # MLX reports a host read during tracing as a Python exception here.
        # Exporting a tracer through NumPy's buffer protocol can skip frame cleanup.
        tokens = input_ids.reshape(-1).tolist()
        keep = len(tokens) if logits_keep is None else min(len(tokens), max(1, int(logits_keep)))
        logits = self._logits_for(tokens[-keep:]) if emit_logits else None
        hidden = mx.zeros((1, len(tokens), 2), dtype=mx.float32)
        if not emit_logits:
            return (None, hidden) if return_hidden else None
        if return_hidden:
            return logits, hidden
        return logits

    def mtp_forward(
        self,
        hidden_states,
        next_token_ids,
        *,
        mtp_cache=None,
        concat_order=None,
        return_hidden: bool = False,
        mtp_hidden_variant: str | None = None,
        position_offset=None,
    ):
        tokens = next_token_ids.reshape(-1).tolist()
        logits = self._logits_for(tokens)
        hidden = mx.zeros((1, len(tokens), 2), dtype=mx.float32)
        if return_hidden:
            return logits, hidden
        return logits


def _runtime(model: _ScriptedModel) -> MTPLXRuntime:
    return MTPLXRuntime(
        model=model,
        tokenizer=_Tokenizer(),
        model_path=Path("tiny-copy"),
        mtp_enabled=True,
        contract=MTPContract(),
    )


def _mtpk(model: _ScriptedModel, prompt: list[int], max_tokens: int):
    return generate_mtpk(
        _runtime(model),
        prompt,
        max_tokens=max_tokens,
        sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
        speculative_depth=1,
        seed=0,
        stop_token_ids=set(),
        verify_strategy="capture_commit",
    )


def _clean_env(monkeypatch) -> None:
    for name in (
        "MTPLX_CONTEXT_COPY",
        "MTPLX_CONTEXT_COPY_K",
        "MTPLX_CONTEXT_COPY_NGMIN",
        "MTPLX_CONTEXT_COPY_NGMAX",
        "MTPLX_CONTEXT_COPY_MINEXT",
        "MTPLX_SKIP_VERIFY_SNAPSHOT",
        # Same reason MTPLX_SKIP_VERIFY_SNAPSHOT is here: both are turbo/
        # sustained profile env (profiles.py), and apply_profile_env writes
        # os.environ for real, so any earlier test in the process that ran a
        # CLI lane through a profile leaves them set. These tests read
        # stats.events, and generation.py gates event recording on
        # MTPLX_DROP_EVENTS, so a leaked "1" silently empties every block
        # assertion here (order-dependent failure, e.g. after
        # tests/test_public_cli.py).
        "MTPLX_DROP_EVENTS",
    ):
        monkeypatch.delenv(name, raising=False)


# --- full-accept copy rounds (mod-8 cycle, prompt continuation agrees) ---


def test_full_accept_rounds_count_probes_rounds_blocks_tokens(monkeypatch):
    _clean_env(monkeypatch)
    out = _mtpk(_ScriptedModel(8, lambda t: t + 1), [0, 1, 2, 3, 4, 5, 6, 7, 0], max_tokens=80)
    stats = out.stats
    assert stats.context_copy_active is True
    assert stats.context_copy_disabled_reason is None
    assert stats.context_copy_rounds >= 2
    # Early cycles probe before the generated tail re-enters a prompt gram.
    assert stats.context_copy_probes > stats.context_copy_rounds
    # The prompt continuation is exactly what the model wants: every proposed
    # block verifies in full.
    assert stats.context_copy_accepted_blocks == stats.context_copy_rounds
    assert stats.context_copy_drafted_tokens == stats.context_copy_accepted_tokens
    assert stats.context_copy_accepted_tokens > 0
    assert sum(stats.context_copy_verify_rows.values()) == stats.context_copy_rounds


def test_kill_switch_disables_and_output_is_byte_identical(monkeypatch):
    _clean_env(monkeypatch)
    on = _mtpk(_ScriptedModel(8, lambda t: t + 1), [0, 1, 2, 3, 4, 5, 6, 7, 0], max_tokens=80)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    off = _mtpk(_ScriptedModel(8, lambda t: t + 1), [0, 1, 2, 3, 4, 5, 6, 7, 0], max_tokens=80)
    assert off.stats.context_copy_active is False
    assert off.stats.context_copy_probes == 0
    assert off.stats.context_copy_rounds == 0
    assert off.stats.context_copy_backoff_tokens == 0
    assert list(on.tokens) == list(off.tokens)


# --- probe misses (non-repeating ramp, tail never matches a prompt gram) ---


def test_probe_misses_count_probes_but_no_rounds(monkeypatch):
    _clean_env(monkeypatch)
    out = _mtpk(_ScriptedModel(64, lambda t: t + 1), [0, 1, 2, 3, 4, 5], max_tokens=40)
    stats = out.stats
    assert stats.context_copy_active is True
    assert stats.context_copy_probes > 0
    assert stats.context_copy_rounds == 0
    assert stats.context_copy_drafted_tokens == 0
    assert stats.context_copy_accepted_blocks == 0
    assert stats.context_copy_accepted_tokens == 0
    assert stats.context_copy_suspensions == 0


# --- passages that go on otherwise ---


def _trap_next(t: int) -> int:
    # Cycle 10..15; every token outside the cycle re-enters it at 10. The
    # prompt continuation after the (10..15) gram is 99, which the model
    # never produces, so every copy round verifies 0 tokens.
    if 10 <= t < 15:
        return t + 1
    return 10


def test_a_passage_that_never_goes_on_as_before_is_hardly_ever_tried(monkeypatch):
    _clean_env(monkeypatch)
    # Every rotation of the 10..15 cycle appears in the prompt, each followed
    # by a token the model never produces.
    cycle = [10, 11, 12, 13, 14, 15]
    prompt = []
    for i in range(6):
        prompt += cycle[i:] + cycle[:i] + [99 - i]
    stats = _mtpk(_ScriptedModel(128, _trap_next), prompt, max_tokens=200).stats
    assert stats.context_copy_active is True
    # Its own answer repeats, so what is copied from there holds.
    wrong = stats.context_copy_rounds - stats.context_copy_accepted_blocks
    assert wrong <= 1, "a copied round that kept nothing"


# --- defaults + public envelope exposure ---


def test_generation_stats_defaults_serialize_context_copy_fields():
    stats = GenerationStats(mode="ar", generated_tokens=0, elapsed_s=0.0, tok_s=0.0)
    payload = stats.to_dict()
    assert payload["context_copy_active"] is False
    assert payload["context_copy_probes"] == 0
    assert payload["context_copy_rounds"] == 0
    assert payload["context_copy_drafted_tokens"] == 0
    assert payload["context_copy_accepted_blocks"] == 0
    assert payload["context_copy_accepted_tokens"] == 0
    assert payload["context_copy_suspensions"] == 0
    assert payload["context_copy_suspended"] is False
    assert payload["context_copy_backoff_tokens"] == 0
    assert payload["context_copy_disabled_reason"] is None


# --- temperature path: probability-ratio acceptance over copy blocks ---


def _mtpk_sampled(
    model: _ScriptedModel,
    prompt: list[int],
    max_tokens: int,
    *,
    temperature: float,
    seed: int,
):
    return generate_mtpk(
        _runtime(model),
        prompt,
        max_tokens=max_tokens,
        sampler=SamplerConfig(temperature=temperature, top_p=1.0, top_k=0),
        speculative_depth=1,
        seed=seed,
        stop_token_ids=set(),
        verify_strategy="capture_commit",
    )


def test_temperature_peaked_model_copy_rounds_fire_and_match_greedy(monkeypatch):
    # Peaked scripted logits (10.0 vs 0.0) make sampling at temp 0.6
    # deterministic in practice, so the copy-on stream must equal the
    # copy-off stream token for token while copy rounds actually fire.
    _clean_env(monkeypatch)
    on = _mtpk_sampled(
        _ScriptedModel(8, lambda t: t + 1),
        [0, 1, 2, 3, 4, 5, 6, 7, 0],
        max_tokens=80,
        temperature=0.6,
        seed=7,
    )
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    off = _mtpk_sampled(
        _ScriptedModel(8, lambda t: t + 1),
        [0, 1, 2, 3, 4, 5, 6, 7, 0],
        max_tokens=80,
        temperature=0.6,
        seed=7,
    )
    assert on.stats.context_copy_active is True
    assert on.stats.context_copy_rounds >= 2
    assert on.stats.context_copy_accepted_tokens > 0
    assert list(on.tokens) == list(off.tokens)


def test_temperature_where_the_prompt_goes_on_otherwise_changes_no_word(monkeypatch):
    # The trap prompt goes on with words the model never wants; the peaked logits
    # make the answer the same whatever is drawn.
    _clean_env(monkeypatch)
    cycle = [10, 11, 12, 13, 14, 15]
    prompt = []
    for i in range(6):
        prompt += cycle[i:] + cycle[:i] + [99 - i]
    on = _mtpk_sampled(_ScriptedModel(128, _trap_next), prompt, max_tokens=200, temperature=0.6, seed=11)
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    off = _mtpk_sampled(_ScriptedModel(128, _trap_next), prompt, max_tokens=200, temperature=0.6, seed=11)
    assert list(on.tokens) == list(off.tokens)


class _SoftModel(_ScriptedModel):
    """60/40 coin between tokens 2 and 3 at every position (temp 1.0)."""

    def __init__(self):
        super().__init__(4, lambda t: 2)

    def _logits_for(self, last_tokens):
        import math

        rows = []
        for _ in last_tokens:
            row = [-1e9, -1e9, math.log(0.6), math.log(0.4)]
            rows.append(row)
        return mx.array([rows], dtype=mx.float32)


def test_temperature_copy_preserves_the_sampling_distribution(monkeypatch):
    # The prompt is a run of 2s, so wherever the answer has written a few 2s the
    # lane proposes more of them. Every word must keep the model's own 60/40 all
    # the same, above all right behind such a run, where the copies stand.
    _clean_env(monkeypatch)
    answers, rounds = [], 0
    for seed in range(120):
        out = _mtpk_sampled(_SoftModel(), [2] * 8, max_tokens=96, temperature=1.0, seed=seed)
        answers.append([int(t) for t in out.tokens])
        rounds += out.stats.context_copy_rounds
    assert rounds > 50
    words = [t for answer in answers for t in answer]
    assert abs(words.count(2) / len(words) - 0.6) < 0.02  # 4 sigma
    behind = [t for answer in answers for i, t in enumerate(answer) if i >= 5 and answer[i - 5 : i] == [2] * 5]
    assert len(behind) > 600 and abs(behind.count(2) / len(behind) - 0.6) < 0.075


def test_public_mtplx_stats_expose_context_copy_counters():
    from mtplx.server.openai import PUBLIC_MTPLX_STATS_KEYS, _public_mtplx_stats

    keys = {
        "context_copy_active",
        "context_copy_probes",
        "context_copy_rounds",
        "context_copy_drafted_tokens",
        "context_copy_accepted_blocks",
        "context_copy_accepted_tokens",
        "context_copy_suspensions",
        "context_copy_suspended",
        "context_copy_backoff_tokens",
        "context_copy_disabled_reason",
    }
    assert keys <= set(PUBLIC_MTPLX_STATS_KEYS)
    generated = {"stats": {key: 1 for key in keys}}
    public = _public_mtplx_stats(generated)
    assert keys <= set(public)


# --- stop-token boundary (copy round must never accept/commit past a stop) ---


def _mtpk_stop(
    model: _ScriptedModel,
    prompt: list[int],
    max_tokens: int,
    *,
    stop: set[int],
    temperature: float = 0.0,
):
    return generate_mtpk(
        _runtime(model),
        prompt,
        max_tokens=max_tokens,
        sampler=SamplerConfig(temperature=temperature, top_p=1.0, top_k=0),
        speculative_depth=1,
        seed=0,
        stop_token_ids=stop,
        verify_strategy="capture_commit",
        capture_final_state=True,
    )


# The prompt holds the whole cycle twice, so the passage that goes on from the
# first words of the answer runs past the stop token.
_CYCLE = 64
_TWO_CYCLE_PROMPT = [*range(_CYCLE), *range(_CYCLE), 0]


def _assert_stop_boundary(out, stop: int) -> None:
    # The copy lane must actually have fired, or this test proves nothing.
    assert out.stats.context_copy_rounds >= 1
    # Emitted tokens end exactly at the first stop token.
    assert list(out.tokens) == list(range(1, stop + 1))
    assert out.finish_reason == "stop"
    final = out.final_state
    assert final is not None
    assert final.generated_token_ids == tuple(out.tokens)
    assert final.safe_to_commit is True
    # Cold-replay contract: the stored final logits row must be the model's
    # next-token distribution AFTER the stop token, not a row selected past
    # the stop from the rest of the accepted copy block.
    assert int(mx.argmax(final.final_logits[0]).item()) == stop + 1
    # Acceptance counters must not count tokens past the stop.
    assert out.stats.context_copy_accepted_tokens < stop


@pytest.mark.parametrize("temperature", [0.0, 0.6])
def test_a_copied_round_ends_at_a_stop_token_wherever_it_stands(monkeypatch, temperature):
    # Peaked one-hot logits: the sampled answer walks the same passage as the greedy one.
    _clean_env(monkeypatch)
    for stop in range(9, 33, 2):
        out = _mtpk_stop(
            _ScriptedModel(_CYCLE, lambda t: t + 1), _TWO_CYCLE_PROMPT, 80, stop={stop}, temperature=temperature
        )
        _assert_stop_boundary(out, stop)


# --- the answer's own text ---


def test_an_answer_that_repeats_itself_is_copied_from_itself(monkeypatch):
    _clean_env(monkeypatch)
    # The prompt holds the cycle once and ends there: what follows is only in the answer.
    on = _mtpk(_ScriptedModel(8, lambda t: t + 1), [0, 1, 2, 3, 4, 5], max_tokens=60)
    assert on.stats.context_copy_rounds > 0
    assert on.stats.context_copy_accepted_blocks == on.stats.context_copy_rounds
    assert list(on.tokens) == [(6 + i) % 8 for i in range(60)]
