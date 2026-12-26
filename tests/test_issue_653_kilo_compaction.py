"""Issue #653 regression tests: Kilo CLI compaction on QSA + SSD session cache.

Issue #653 reported that after compacting a session in Kilo CLI while serving
Qwen3.8-Flash-Next with ``--ssd-session-cache-dir`` on MTPLX 2.12.2, the model
lost track of tasks in flight and repeated earlier read-only checks.

The root cause was the QSA SSD near-prefix pooled-key bug (#635, fixed in
2.12.3 and retained in V3): restoring a shorter compacted turn from a longer
pre-compaction SSD donor left ``QSACache`` pooled block keys at the donor's
full length, causing sparse attention to score against pre-compaction blocks.

These tests pin all three surfaces involved in a compacted coding-agent turn:
1. Message normalization preserves compacted summaries and in-flight tasks
   across consecutive user turns and mid-conversation system/developer notes.
2. Committed-reasoning substitution refuses to mix pre-compaction assistant
   reasoning into compacted turns under the same session.
3. Same-session compacted restore from the SSD cold tier on a real Flash-Next
   ``QSACache`` + ``Attention`` layer matches a cold prefill with zero bleed
   from the evicted pre-compaction history, and legacy pre-v2 fingerprints are
   rejected.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import pytest

import mtplx.server.openai as srv
from mtplx.cache_bank import SessionBankColdTier
from mtplx.cache_state import CacheSnapshot
from mtplx.models.qwen4_exp import Attention, QSACache, TextArgs
from mtplx.session_bank import SessionBank

RATIO = 4
BLOCK = 256
SYSTEM_AND_TOOLS = 2 * BLOCK
PRE_COMPACT_TAIL = 2 * BLOCK
COMPACT_SUMMARY = 64
FOLLOWUP = 16
TEMPLATE = "kilo-cli-template"
POLICY_V2 = "kv_quant=off|qsa_pooled_index=v2"
POLICY_LEGACY = "kv_quant=off"


def _args() -> TextArgs:
    return TextArgs(
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=16,
        indexer_compress_ratio=RATIO,
    )


class _Recurrent:
    def __init__(self, value: float | None = None):
        # Two slots, as the real layer has: empty in a new cache, both filled by the first token.
        self.state = [None, None] if value is None else [mx.full((2, 2), value), mx.full((2, 2), -value)]
        self.meta_state = ("owned_recurrent_state", "persistent_eval")

    def is_trimmable(self) -> bool:
        return False

    def replace_state(self, value) -> None:
        self.state = list(value)


class _Runtime:
    model_path = Path("models/flash-next-compaction-test")
    mtp_enabled = False

    def make_cache(self):
        return [QSACache(RATIO), _Recurrent()]

    def make_mtp_cache(self):
        return []


def _hidden(tokens: int, seed: int) -> mx.array:
    mx.random.seed(seed)
    return mx.random.normal((1, tokens, 64)).astype(mx.float32)


def _boundary(value: float) -> CacheSnapshot:
    return CacheSnapshot(
        states=(None, [mx.full((2, 2), value), mx.full((2, 2), -value)]),
        meta_states=(None, ("owned_recurrent_state", "persistent_eval")),
    )


def test_kilo_compaction_message_normalization_preserves_in_flight_tasks():
    class _CaptureTokenizer:
        chat_template = "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}"

        def __init__(self) -> None:
            self.captured_messages: list[dict[str, object]] = []

        def apply_chat_template(
            self,
            messages: list[dict[str, object]],
            *,
            tokenize: bool = False,
            **_kwargs,
        ):
            self.captured_messages = [dict(m) for m in messages]
            rendered = "\n".join(
                f"{m.get('role')}: {m.get('content') or ''}" for m in messages
            )
            return self.encode(rendered) if tokenize else rendered

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(ch) for ch in text]

    messages = [
        srv.ChatMessage(role="system", content="You are Kilo Code."),
        srv.ChatMessage(
            role="user",
            content=(
                "Conversation summary:\n"
                "Completed: read config.py and tests.\n"
                "Tasks in flight:\n"
                "- [in_progress] Patch auth middleware in src/auth.ts\n"
                "- [pending] Run unit tests"
            ),
        ),
        srv.ChatMessage(
            role="developer",
            content="Resume the active tasks directly without re-reading unchanged files.",
        ),
        srv.ChatMessage(
            role="user",
            content="Continue with src/auth.ts now.",
        ),
    ]

    tokenizer = _CaptureTokenizer()
    token_ids = srv._encode_messages_uncached(
        tokenizer,
        messages,
        enable_thinking=False,
    )
    assert token_ids
    normalized = tokenizer.captured_messages
    combined = "\n".join(str(m.get("content") or "") for m in normalized)
    assert normalized[0]["role"] == "system"
    assert "Patch auth middleware in src/auth.ts" in combined
    assert "Run unit tests" in combined
    assert "Resume the active tasks directly" in combined
    assert "Continue with src/auth.ts now." in combined
    # Consecutive user/reminder content is merged into valid chat roles without loss.
    assert any(m["role"] == "user" for m in normalized[1:])


def test_kilo_compaction_never_injects_pre_compaction_committed_reasoning():
    committed_turns = [
        (
            "Let me inspect the repository status and read package.json first.",
            "Checked git status and package.json.",
            "",
        ),
        (
            "Still reading files before making edits.",
            "Finished initial read-only inspection.",
            "",
        ),
    ]
    compacted_messages = [
        srv.ChatMessage(role="system", content="You are Kilo Code."),
        srv.ChatMessage(
            role="user",
            content="Compacted summary: finish patching src/auth.ts and run tests.",
        ),
        srv.ChatMessage(
            role="assistant",
            content="Understood. Applying the patch to src/auth.ts now.",
        ),
        srv.ChatMessage(role="user", content="Proceed."),
    ]

    canon, substituted = srv._substitute_committed_reasoning_messages(
        compacted_messages, committed_turns
    )
    assert substituted == 0
    assert len(canon) == len(compacted_messages)
    for msg in canon:
        assert getattr(msg, "reasoning_content", None) in (None, "")
        assert "inspect the repository status" not in str(msg.content or "")


def test_kilo_same_session_qsa_ssd_compaction_matches_cold_prefill_without_bleed(
    tmp_path: Path,
):
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(7)
        layer = Attention(_args())
        mx.eval(layer.parameters())

        tier = SessionBankColdTier(
            base_dir=tmp_path / "session-bank", mode="on", min_prefix_tokens=1
        )
        tier._free_disk_bytes = lambda: None
        bank = SessionBank(
            max_entries=8,
            max_bytes=1 << 30,
            per_session_max_bytes=1 << 30,
            cold_tier=tier,
        )

        shared_ids = list(range(SYSTEM_AND_TOOLS))
        pre_compact_ids = [10_000 + i for i in range(PRE_COMPACT_TAIL)]
        compact_summary_ids = [20_000 + i for i in range(COMPACT_SUMMARY)]
        followup_ids = [30_000 + i for i in range(FOLLOWUP)]

        h_shared = _hidden(SYSTEM_AND_TOOLS, seed=11)
        h_pre = _hidden(PRE_COMPACT_TAIL, seed=12)
        h_compact = _hidden(COMPACT_SUMMARY, seed=13)
        h_followup = _hidden(FOLLOWUP, seed=14)

        # Turn 1 (pre-compaction): long session saved to SSD cold tier under session "kilo-1".
        runtime = _Runtime()
        donor_qsa = QSACache(RATIO)
        mx.eval(layer(h_shared, donor_qsa))
        mx.eval(layer(h_pre, donor_qsa))
        donor_tokens = shared_ids + pre_compact_ids
        entry = bank.put(
            runtime=runtime,
            token_ids=donor_tokens,
            cache=[donor_qsa, _Recurrent(1.0)],
            logits=mx.zeros((1, 8)),
            hidden=None,
            session_id="kilo-1",
            template_hash=TEMPLATE,
            policy_fingerprint=POLICY_V2,
            snapshot_epoch=len(donor_tokens),
            gdn_boundaries=[(SYSTEM_AND_TOOLS, _boundary(1.0), mx.zeros((1, 1, 4)))],
        )
        assert entry is not None
        assert tier.flush(timeout_s=10.0) is True

        # Evict RAM so the compacted turn must restore from the SSD cold tier.
        bank.clear()

        # Legacy pre-2.12.3 policy fingerprint must never cross-restore against v2.
        compacted_prompt = shared_ids + compact_summary_ids
        legacy_candidates = bank.near_prefix_candidates(
            compacted_prompt,
            block_size=BLOCK,
            block_min_matched_tokens=SYSTEM_AND_TOOLS,
            allow_block_prefix=True,
            model_path=str(runtime.model_path),
            mtp_enabled=runtime.mtp_enabled,
            template_hash=TEMPLATE,
            policy_fingerprint=POLICY_LEGACY,
        )
        assert legacy_candidates == []

        # Turn 2 (post-compaction under the SAME session_id): shorter than donor,
        # sharing only system+tools prefix, followed by new compacted task summary.
        candidates = bank.near_prefix_candidates(
            compacted_prompt,
            block_size=BLOCK,
            block_min_matched_tokens=SYSTEM_AND_TOOLS,
            allow_block_prefix=True,
            model_path=str(runtime.model_path),
            mtp_enabled=runtime.mtp_enabled,
            template_hash=TEMPLATE,
            policy_fingerprint=POLICY_V2,
        )
        assert candidates, bank.last_prefix_diagnostic
        matched_entry, matched_tokens = candidates[0]
        assert matched_entry.session_id == "kilo-1"
        assert getattr(matched_entry, "cache_source", None) == "ssd"
        assert matched_entry.prefix_len == SYSTEM_AND_TOOLS + PRE_COMPACT_TAIL
        assert matched_entry.cache_snapshot_prefix_len == SYSTEM_AND_TOOLS

        restored = bank.restore_entry_prefix_cache(
            runtime, matched_entry, matched_tokens, mode="clone"
        )
        assert restored is not None
        restored_cache, _mtp, _mode, restore_point, _hidden_last = restored
        assert restore_point == SYSTEM_AND_TOOLS
        assert restored_cache[0].offset == SYSTEM_AND_TOOLS
        assert restored_cache[0].pooled_len == SYSTEM_AND_TOOLS // RATIO

        out_compact = layer(h_compact, restored_cache[0])
        out_followup = layer(h_followup, restored_cache[0])
        mx.eval(out_compact, out_followup)

        # Ground truth: fresh cold prefill of [system+tools, compacted_summary, followup].
        cold_cache = QSACache(RATIO)
        mx.eval(layer(h_shared, cold_cache))
        ref_compact = layer(h_compact, cold_cache)
        ref_followup = layer(h_followup, cold_cache)
        mx.eval(ref_compact, ref_followup)

        assert mx.allclose(out_compact, ref_compact, atol=1e-5, rtol=1e-5).item()
        assert mx.allclose(out_followup, ref_followup, atol=1e-5, rtol=1e-5).item()
    finally:
        mx.set_default_device(previous)
