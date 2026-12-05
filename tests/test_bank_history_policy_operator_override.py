"""The session bank names the MTP-history policy generation actually runs.

``MTPLX_MTP_HISTORY_POLICY`` (or ``mtplx serve --mtp-history-policy``) is the
documented way around the committed-history verify stall on M1 and M2 GPUs
(#400: 4 to 5 tok/s with ``committed``, 29 to 33 with ``cycle``).
``restore_or_prefill_prompt_state`` resolves that override over the requested
``committed``, so its own lookups and prompt store used ``cycle``, while every
store and lookup the server makes (the generation-final save, the block-prefix
save, the near-prefix probe, the fingerprint) kept saying ``committed``. The
bank refuses an entry whose policy does not match the lookup's, so with the
override on, the next turn never found the conversation it had just saved and
read the whole prompt again (an M2 Ultra in #422: every turn ``cache_source:
none``, first token 166 s at 76K tokens and 292 s at 108K).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mtplx.generation import _resolve_mtp_history_policy
from mtplx.server.openai import (
    _bank_history_policy,
    _generation_final_bank_metadata,
    _policy_fingerprint,
)
from mtplx.session_bank import _mtp_history_policy_compatible

ENV = "MTPLX_MTP_HISTORY_POLICY"
CYCLE_FAMILY = ("cycle", "none", "off")
COMMITTED_FAMILY = (None, "committed", "full", "last_window", "window", "auto")


def _state(*, mtp_enabled: bool = True) -> SimpleNamespace:
    args = SimpleNamespace(
        strip_assistant_reasoning_history=False,
        adaptive_policy="none",
        online_correction_cache=False,
        online_correction_cache_min_depth=1,
        online_correction_cache_key="local_prefix",
        prompt_correction_cache=False,
        prompt_correction_cache_min_depth=2,
        online_hidden_corrector_alpha=0.25,
        online_hidden_corrector_decay=0.7,
        online_hidden_corrector_warmup=2,
        online_hidden_corrector_max_feed_depth=2,
        online_hidden_corrector_key="token",
    )
    return SimpleNamespace(
        args=args,
        template_hash="template",
        draft_head_identity="draft",
        runtime=SimpleNamespace(mtp_enabled=mtp_enabled),
    )


def _set_override(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)


@pytest.mark.parametrize("override", CYCLE_FAMILY + COMMITTED_FAMILY)
@pytest.mark.parametrize("prompt_tokens", [512, 20_000])
def test_the_bank_identity_is_the_policy_generation_resolves(
    monkeypatch: pytest.MonkeyPatch, override: str | None, prompt_tokens: int
) -> None:
    _set_override(monkeypatch, override)
    banked = _bank_history_policy(_state())
    # The server hands generation this same string as the requested policy;
    # generation applies the operator's override on top of it.
    resolved = _resolve_mtp_history_policy(banked, prompt_tokens)
    assert _mtp_history_policy_compatible(banked, resolved), (override, banked, resolved)
    assert _mtp_history_policy_compatible(resolved, banked), (override, banked, resolved)


@pytest.mark.parametrize("override", CYCLE_FAMILY)
def test_a_generation_final_save_under_cycle_is_found_by_the_next_turn(
    monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    _set_override(monkeypatch, override)
    state = _state()
    # Under cycle there is no committed draft-head history to save.
    saved = _generation_final_bank_metadata(
        state, SimpleNamespace(final_committed_mtp_cache=None), token_count=40_000
    )
    next_turn_lookup = _resolve_mtp_history_policy(_bank_history_policy(state), 40_100)
    assert next_turn_lookup == "cycle"
    assert saved["mtp_history_policy"] == "cycle"
    assert _mtp_history_policy_compatible(saved["mtp_history_policy"], next_turn_lookup)
    assert "mtp_history_policy=cycle" in _policy_fingerprint(state, thinking_enabled=True)


@pytest.mark.parametrize("override", COMMITTED_FAMILY)
def test_without_a_cycle_override_nothing_changes(
    monkeypatch: pytest.MonkeyPatch, override: str | None
) -> None:
    """Every saved conversation keeps its identity unless the operator asked
    for cycle: the label and the fingerprint are the committed ones."""
    monkeypatch.delenv(ENV, raising=False)
    baseline = _policy_fingerprint(_state(), thinking_enabled=True)
    _set_override(monkeypatch, override)
    assert _bank_history_policy(_state()) == "committed"
    assert _policy_fingerprint(_state(), thinking_enabled=True) == baseline
    assert "mtp_history_policy=committed" in baseline


@pytest.mark.parametrize("override", CYCLE_FAMILY + COMMITTED_FAMILY)
def test_an_ar_only_runtime_banks_under_cycle_whatever_the_override(
    monkeypatch: pytest.MonkeyPatch, override: str | None
) -> None:
    _set_override(monkeypatch, override)
    assert _bank_history_policy(_state(mtp_enabled=False)) == "cycle"


@pytest.mark.parametrize("profile_name", ["sustained", "turbo"])
def test_sustained_and_turbo_profiles_auto_window_128k_qsa_without_blocking_override(
    monkeypatch: pytest.MonkeyPatch, profile_name: str
) -> None:
    """Sustained and Turbo profiles no longer stamp MTPLX_MTP_HISTORY_POLICY=committed,
    so fresh 131,072-token QSA requests auto-window to last_window (8,192), while
    <128K, non-QSA, and explicit operator MTPLX_MTP_HISTORY_POLICY=committed still
    resolve to committed."""
    from mtplx.generation import _mtp_history_last_window_tokens
    from mtplx.profiles import SUSTAINED_PREFILL_ENV, apply_profile_env, get_profile

    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv("MTPLX_MTP_HISTORY_LAST_WINDOW", raising=False)
    assert ENV not in SUSTAINED_PREFILL_ENV

    prof = get_profile(profile_name)
    assert ENV not in prof.env_dict()

    # Apply the profile env into process env as `mtplx serve` does at startup.
    env_map: dict[str, str] = {}
    apply_profile_env(profile_name, environ=env_map)
    assert ENV not in env_map
    for key, val in env_map.items():
        monkeypatch.setenv(key, val)

    assert _resolve_mtp_history_policy("committed", 131_072, indexer_budget=2048) == "last_window"
    assert _mtp_history_last_window_tokens() == 8_192
    assert _resolve_mtp_history_policy("committed", 131_071, indexer_budget=2048) == "committed"
    assert _resolve_mtp_history_policy("committed", 131_072, indexer_budget=0) == "committed"

    # Explicit operator override still forces committed even at >=128K QSA.
    monkeypatch.setenv(ENV, "committed")
    assert _resolve_mtp_history_policy("committed", 131_072, indexer_budget=2048) == "committed"


def test_restored_session_crossing_128k_windows_draft_history_preserving_full_target_kv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Extending a restored 131,071-token session-bank entry to 131,072 tokens
    windows the restored draft/MTP QSACache to <= 8,192 rows with aligned pooled
    blocks & accurate mtp_history_position_base while preserving full 131,072-token
    target KV cache and leaving the bank entry's original draft cache unmutated."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    from mtplx.generation import _mtp_cache_offset, restore_or_prefill_prompt_state
    from mtplx.models.qwen4_exp import QSACache

    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv("MTPLX_MTP_HISTORY_LAST_WINDOW", raising=False)
    monkeypatch.setenv("MTPLX_SESSION_STORE_ON_PREFILL", "0")

    prefix_len = 131_071
    draft_orig_rows = prefix_len - 1  # 131,070 rows in committed draft cache

    # Tiny Hkv=1, D=4 synthetic caches (~3.5 MB total, well under 10 MB).
    target_kv = KVCache()
    target_kv.state = (
        mx.zeros((1, 1, prefix_len, 4), dtype=mx.bfloat16),
        mx.zeros((1, 1, prefix_len, 4), dtype=mx.bfloat16),
    )
    draft_qsa = QSACache(compress_ratio=4)
    draft_qsa.state = (
        mx.zeros((1, 1, draft_orig_rows, 4), dtype=mx.bfloat16),
        mx.zeros((1, 1, draft_orig_rows, 4), dtype=mx.bfloat16),
        mx.zeros((1, draft_orig_rows, 4), dtype=mx.bfloat16),
        mx.zeros((1, draft_orig_rows // 4, 4), dtype=mx.bfloat16),
    )
    mx.eval(
        target_kv.keys,
        target_kv.values,
        draft_qsa.kv.keys,
        draft_qsa.kv.values,
        draft_qsa.raw_keys,
        draft_qsa.pooled,
    )

    append_calls: list[tuple[int, int | None]] = []

    class _FakeQsaMtpRuntime:
        mtp_enabled = True
        model_path = "/fake/qwen4"
        contract = SimpleNamespace(
            base_hidden_variant="post_norm",
            mtp_hidden_variant="post_norm",
            mtp_position_mode="cache",
        )
        model = SimpleNamespace(
            language_model=SimpleNamespace(args=SimpleNamespace(indexer_budget=2048))
        )
        diagnostic_counters: dict[str, int] = {}

        def make_mtp_cache(self):
            return [QSACache(compress_ratio=4)]

        def forward_ar(
            self,
            token_array,
            *,
            cache,
            return_hidden=False,
            hidden_variant="post_norm",
            emit_logits=True,
            logits_keep=None,
            input_embeddings=None,
        ):
            s = int(token_array.shape[1])
            cache[0].update_and_fetch(
                mx.zeros((1, 1, s, 4), dtype=mx.bfloat16),
                mx.zeros((1, 1, s, 4), dtype=mx.bfloat16),
            )
            logits = mx.zeros((1, 1 if logits_keep == 1 else s, 16), dtype=mx.float32)
            if return_hidden:
                hidden = mx.zeros((1, s, 4), dtype=mx.bfloat16)
                return logits, hidden
            return logits

        def update_mtp_cache(
            self,
            hidden_states,
            token_array,
            *,
            mtp_cache,
            mtp_hidden_variant="post_norm",
            position_offset=None,
            input_embeddings=None,
        ):
            s = int(token_array.shape[1])
            append_calls.append((s, position_offset))
            qsa = mtp_cache[0]
            qsa.write_raw(mx.zeros((1, s, 4), dtype=mx.bfloat16))
            qsa.kv.update_and_fetch(
                mx.zeros((1, 1, s, 4), dtype=mx.bfloat16),
                mx.zeros((1, 1, s, 4), dtype=mx.bfloat16),
            )
            nb_total = qsa.offset // qsa.ratio
            if nb_total > qsa.pooled_len:
                qsa.write_pooled(
                    mx.zeros((1, nb_total - qsa.pooled_len, 4), dtype=mx.bfloat16),
                    qsa.pooled_len,
                    nb_total,
                )
            return hidden_states

    restored_bundle = SimpleNamespace(
        entry=SimpleNamespace(
            prefix_len=prefix_len,
            token_ids=None,
            token_hash="abc",
            gdn_boundaries=[],
            lazy_kv=False,
            cold_encode_completed_at=None,
        ),
        cache=[target_kv],
        logits=mx.zeros((1, 16), dtype=mx.float32),
        hidden=mx.zeros((1, 1, 4), dtype=mx.bfloat16),
        mtp_history_cache=[draft_qsa],
        restore_mode="ram_clone",
        cache_source="ram",
        ssd_cache_hit=False,
        ssd_cached_tokens=0,
        ssd_restore_s=0.0,
    )

    class _FakeBank:
        def match_exact_prefix(self, *a, **kw):
            return restored_bundle.entry

        def restore(self, *a, **kw):
            return restored_bundle

    rt = _FakeQsaMtpRuntime()
    prompt_ids = [1] * (prefix_len + 1)  # 131,071 -> 131,072 tokens!
    state = restore_or_prefill_prompt_state(
        rt,
        prompt_ids,
        mtp_history_policy="committed",
        session_bank=_FakeBank(),
        store_prefix_snapshot=False,
    )

    assert state.mtp_history_policy == "last_window"
    assert state.mtp_history_window_tokens == 8_192
    # Target KV cache stays full 131,072 tokens!
    assert state.trunk_cache[0].offset == 131_072
    # Draft MTP history cache is trimmed to <= 8,192 rows with 4-aligned pooled blocks!
    draft_after = state.committed_mtp_cache[0]
    assert draft_after is not draft_qsa
    assert 0 < _mtp_cache_offset(state.committed_mtp_cache) <= 8_192
    assert draft_after.offset == 8_191
    assert draft_after.pooled_len == draft_after.offset // 4
    assert state.mtp_history_position_base == (len(prompt_ids) - 1) - draft_after.offset
    assert append_calls == [(1, 131_070)]
    # Original bank draft cache was never mutated in place (lease_back safety).
    assert draft_qsa.offset == draft_orig_rows


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
def test_window_restored_mtp_history_cache_preserves_zero_based_rope_positions(
    dtype_name: str,
) -> None:
    """Windowing a restored QSA MTP cache (96 dropped / 32 retained) re-anchors
    RoPE on kept K and pooled indexer blocks so next-attention output matches a
    fresh local 32-token window (< 1e-3 diff) instead of suffering a ~0.08+ RoPE shift."""
    import mlx.core as mx
    import numpy as np

    from mtplx.generation import _window_restored_mtp_history_cache
    from mtplx.models import qwen4_exp

    dtype = mx.bfloat16 if dtype_name == "bfloat16" else mx.float16
    mx.random.seed(42)
    args = qwen4_exp.TextArgs(
        model_type="qwen4_moe",
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=128,
        rms_norm_eps=1e-6,
        layer_types=["linear_attention", "full_attention"],
        hc_count=2,
        hc_lowrank=16,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=16,  # < 32 so QSA sparse block selection is genuinely active
        indexer_compress_ratio=4,
        partial_rotary_factor=0.5,
        num_experts=0,
        mtp_num_hidden_layers=1,
    )
    mtp = qwen4_exp.Qwen4ExpMTP(args)
    mtp.set_dtype(dtype)
    mtp.eval()
    mx.eval(mtp.parameters())
    attn = mtp.layers[0].self_attn

    drop_n, keep_n = 96, 32
    total_n = drop_n + keep_n
    x_all = (mx.random.normal((1, total_n + 1, args.hidden_size)) * 1.0).astype(dtype)
    mx.eval(x_all)

    # 1. Build full 128-token cache and fresh local 32-token window ground truth.
    c_full = [qwen4_exp.QSACache(compress_ratio=4)]
    attn(x_all[:, :total_n, :], c_full[0])

    c_fresh = [qwen4_exp.QSACache(compress_ratio=4)]
    attn(x_all[:, drop_n:total_n, :], c_fresh[0])
    out_fresh = attn(x_all[:, total_n:, :], c_fresh[0])

    # 2. Contrast check: naive un-derotated slice exhibits large RoPE position shift (> 0.05).
    c_naive = qwen4_exp.QSACache(compress_ratio=4)
    c_naive.state = (
        mx.contiguous(c_full[0].kv.keys[:, :, drop_n:total_n, :]),
        mx.contiguous(c_full[0].kv.values[:, :, drop_n:total_n, :]),
        mx.contiguous(c_full[0].raw_keys[:, drop_n:total_n, :]),
        mx.contiguous(c_full[0].pooled[:, drop_n // 4 : total_n // 4, :]),
    )
    out_naive = attn(x_all[:, total_n:, :], c_naive)

    # 3. Real _window_restored_mtp_history_cache re-anchors RoPE to zero-based window.
    fake_rt = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(mtp=mtp)),
        make_mtp_cache=lambda: [qwen4_exp.QSACache(compress_ratio=4)],
    )
    c_win, dropped = _window_restored_mtp_history_cache(
        fake_rt,
        c_full,
        max_rows=keep_n,
        mtp_position_mode="cache",
    )
    assert dropped == drop_n
    assert c_win[0] is not c_full[0]
    assert c_win[0].offset == keep_n
    assert c_win[0].pooled_len == keep_n // 4
    assert c_full[0].offset == total_n  # bank source never mutated

    out_win = attn(x_all[:, total_n:, :], c_win[0])
    mx.eval(out_fresh, out_naive, out_win)

    naive_diff = float(
        np.abs(
            np.asarray(out_naive.astype(mx.float32))
            - np.asarray(out_fresh.astype(mx.float32))
        ).max()
    )
    win_diff = float(
        np.abs(
            np.asarray(out_win.astype(mx.float32))
            - np.asarray(out_fresh.astype(mx.float32))
        ).max()
    )
    assert naive_diff > 0.05, f"expected naive un-derotated slice to drift, got {naive_diff:.4f}"
    assert win_diff < 1e-3, f"windowed RoPE-reanchored diff ({dtype_name}): {win_diff:.5f}"


def test_131k_prefill_rows_scope_does_not_leak_into_8192_draft_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When an outer trunk prefill_rows_scope(139_264) wraps a 131,072-token
    QSA prefill whose draft head auto-windows to 8,192 tokens, the draft head's
    prefill_rows_scope MUST be scoped to 8,192 (NOT 131K / 139,264), so draft KV
    and raw_keys allocate only 8,192 rows across both streaming cold prefill and
    restored suffix prefill."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    from mtplx.generation import restore_or_prefill_prompt_state
    from mtplx.models.qwen4_exp import QSACache, qsa_rows_target_value
    from mtplx.one_copy import prefill_rows_scope

    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv("MTPLX_MTP_HISTORY_LAST_WINDOW", raising=False)
    monkeypatch.setenv("MTPLX_SESSION_STORE_ON_PREFILL", "0")
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "16384")

    trunk_targets_seen: list[int] = []
    draft_targets_seen: list[int] = []

    class _SpyRuntime:
        mtp_enabled = True
        model_path = "/fake/qwen4"
        contract = SimpleNamespace(
            base_hidden_variant="post_norm",
            mtp_hidden_variant="post_norm",
            mtp_position_mode="cache",
        )
        model = SimpleNamespace(
            language_model=SimpleNamespace(args=SimpleNamespace(indexer_budget=2048))
        )
        diagnostic_counters: dict[str, int] = {}

        def make_cache(self):
            return [KVCache()]

        def make_mtp_cache(self):
            return [QSACache(compress_ratio=4)]

        def forward_ar(
            self,
            token_array,
            *,
            cache,
            return_hidden=False,
            hidden_variant="post_norm",
            emit_logits=True,
            logits_keep=None,
            input_embeddings=None,
        ):
            trunk_targets_seen.append(qsa_rows_target_value())
            s = int(token_array.shape[1])
            cache[0].offset += s
            logits = mx.zeros((1, 1 if logits_keep == 1 else s, 8), dtype=mx.float32)
            if return_hidden:
                return logits, mx.zeros((1, s, 4), dtype=mx.bfloat16)
            return logits

        def update_mtp_cache(
            self,
            hidden_states,
            token_array,
            *,
            mtp_cache,
            mtp_hidden_variant="post_norm",
            position_offset=None,
            input_embeddings=None,
        ):
            draft_targets_seen.append(qsa_rows_target_value())
            s = int(token_array.shape[1])
            qsa = mtp_cache[0]
            qsa.write_raw(mx.zeros((1, s, 4), dtype=mx.bfloat16))
            qsa.kv.update_and_fetch(
                mx.zeros((1, 1, s, 4), dtype=mx.bfloat16),
                mx.zeros((1, 1, s, 4), dtype=mx.bfloat16),
            )
            nb_total = qsa.offset // qsa.ratio
            if nb_total > qsa.pooled_len:
                qsa.write_pooled(
                    mx.zeros((1, nb_total - qsa.pooled_len, 4), dtype=mx.bfloat16),
                    qsa.pooled_len,
                    nb_total,
                )
            return hidden_states

    rt = _SpyRuntime()
    prompt_ids = [1] * 131_072
    outer_trunk_target = 139_264

    with prefill_rows_scope(outer_trunk_target):
        state = restore_or_prefill_prompt_state(
            rt,
            prompt_ids,
            mtp_history_policy="committed",
            store_prefix_snapshot=False,
        )
        # Outer trunk scope remains intact after restore_or_prefill_prompt_state returns.
        assert qsa_rows_target_value() == outer_trunk_target

    assert state.mtp_history_policy == "last_window"
    assert state.mtp_history_window_tokens == 8_192
    assert trunk_targets_seen and all(t == outer_trunk_target for t in trunk_targets_seen)
    assert draft_targets_seen and all(t == 8_192 for t in draft_targets_seen), draft_targets_seen
    draft_qsa = state.committed_mtp_cache[0]
    assert draft_qsa.offset == 8_192
    assert int(draft_qsa.kv.keys.shape[2]) == 8_192
    assert int(draft_qsa.raw_keys.shape[1]) == 8_192
    assert int(draft_qsa.pooled.shape[1]) == 2_048

    # Also verify restored suffix path inside outer prefill_rows_scope(139_264).
    draft_targets_seen.clear()
    prefix_len = 131_071
    target_kv = KVCache()
    target_kv.offset = prefix_len
    draft_orig = QSACache(compress_ratio=4)
    draft_orig.state = (
        mx.zeros((1, 1, prefix_len - 1, 4), dtype=mx.bfloat16),
        mx.zeros((1, 1, prefix_len - 1, 4), dtype=mx.bfloat16),
        mx.zeros((1, prefix_len - 1, 4), dtype=mx.bfloat16),
        mx.zeros((1, (prefix_len - 1) // 4, 4), dtype=mx.bfloat16),
    )
    restored_bundle = SimpleNamespace(
        entry=SimpleNamespace(
            prefix_len=prefix_len,
            token_ids=None,
            token_hash="abc",
            gdn_boundaries=[],
            lazy_kv=False,
            cold_encode_completed_at=None,
        ),
        cache=[target_kv],
        logits=mx.zeros((1, 8), dtype=mx.float32),
        hidden=mx.zeros((1, 1, 4), dtype=mx.bfloat16),
        mtp_history_cache=[draft_orig],
        restore_mode="ram_clone",
        cache_source="ram",
        ssd_cache_hit=False,
        ssd_cached_tokens=0,
        ssd_restore_s=0.0,
    )

    class _FakeBank:
        def match_exact_prefix(self, *a, **kw):
            return restored_bundle.entry

        def restore(self, *a, **kw):
            return restored_bundle

    with prefill_rows_scope(outer_trunk_target):
        suffix_state = restore_or_prefill_prompt_state(
            rt,
            prompt_ids,
            mtp_history_policy="committed",
            session_bank=_FakeBank(),
            store_prefix_snapshot=False,
        )
        assert qsa_rows_target_value() == outer_trunk_target

    assert draft_targets_seen == [8_192], draft_targets_seen
    suffix_draft_qsa = suffix_state.committed_mtp_cache[0]
    assert int(suffix_draft_qsa.kv.keys.shape[2]) == 8_192
    assert int(suffix_draft_qsa.raw_keys.shape[1]) == 8_192
