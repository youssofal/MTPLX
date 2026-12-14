"""Isolated offline CPU tests for default-on native drafting on dense vision packs.

Never mutates the global MLX default device at import time; every test scopes
and restores ``mx.default_device()`` to CPU inside an explicit fixture.
No real model weights, Metal GPU execution, fans, network, or live services.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_VOCAB = 32


@pytest.fixture(autouse=True)
def _scoped_cpu_env(monkeypatch):
    import mlx.core as mx

    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.delenv("MTPLX_QWEN4_LAUNCH_CUTS", raising=False)
    monkeypatch.delenv("MTPLX_DROP_EVENTS", raising=False)
    monkeypatch.delenv("MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN", raising=False)
    monkeypatch.delenv("MTPLX_QWEN4_DRAFT_CHAIN_PIPELINE", raising=False)
    monkeypatch.delenv("MTPLX_QWEN4_DRAFT_INPLACE_WAIT", raising=False)
    monkeypatch.setenv("MTPLX_OVERDRIVE_FORBID_LIVE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    try:
        yield mx
    finally:
        mx.set_default_device(previous)


class _FakeDraftSite:
    """Minimal ReplaySite stand-in for offline CPU tests of generation.py."""

    def __init__(self, schedule: list[str] | None = None) -> None:
        self.schedule = list(schedule or [])
        self.counters: dict[str, object] = {
            "calls": 0,
            "native": 0,
            "native_calls": 0,
            "fallback": Counter(),
        }

    def step(self) -> bool:
        """Advance one site call; return True for live native, False for fallback."""
        action = self.schedule.pop(0) if self.schedule else "native"
        self.counters["calls"] = int(self.counters["calls"]) + 1
        if action == "native":
            self.counters["native"] = int(self.counters["native"]) + 1
            self.counters["native_calls"] = int(self.counters["native_calls"]) + 1
            return True
        self.counters["fallback"][action] += 1
        return False

    def snapshot(self) -> dict[str, object]:
        return {
            "calls": int(self.counters["calls"]),
            "native": int(self.counters["native"]),
            "native_calls": int(self.counters["native_calls"]),
            "fallback": dict(self.counters["fallback"]),
        }

    def report(self, *, since: dict[str, object] | None = None) -> dict[str, object]:
        base = since or {}
        base_fb = base.get("fallback") or {}
        fb = {
            k: int(v) - int(base_fb.get(k, 0))
            for k, v in self.counters["fallback"].items()
            if int(v) - int(base_fb.get(k, 0)) > 0
        }
        return {
            "site": "qwen35.draft",
            "calls": int(self.counters["calls"]) - int(base.get("calls", 0)),
            "native": int(self.counters["native"]) - int(base.get("native", 0)),
            "native_calls": int(self.counters["native_calls"]) - int(base.get("native_calls", 0)),
            "fallback": fb,
        }


def _make_generation_runtime(*, site: _FakeDraftSite | None = None, kv_cap: int = 256, kv_offset: int = 0):
    """Tiny CPU-only runtime exercising generate_mtpk's dense Qwen3.5 draft paths."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    from mtplx.mtp_patch import MTPContract
    from mtplx.runtime import MTPLXRuntime

    _FRSPEC_ROWS = _VOCAB - 4
    rng = np.random.default_rng(20261214)
    target_table = rng.normal(0.0, 1.5, size=(_VOCAB, _VOCAB)).astype(np.float32)
    draft_table = (target_table + rng.normal(0.0, 0.35, size=(_VOCAB, _VOCAB))).astype(np.float32)
    for row in range(_VOCAB):
        target_table[row, (row + 1) % _FRSPEC_ROWS] += 2.4
        draft_table[row, (row + 1) % _FRSPEC_ROWS] += 2.4
    draft_table[:, _FRSPEC_ROWS:] = -1e9
    target_mx = mx.array(target_table)
    draft_mx = mx.array(draft_table)

    class _Tok:
        eos_token_id = -1

        def decode(self, token_ids, **_kwargs):
            return " ".join(str(int(t)) for t in token_ids)

    class _StubFrspecHead:
        def __init__(self, rows: int, vocab_rows: int) -> None:
            self._ids = mx.arange(rows, dtype=mx.int32)
            self._rows = int(rows)
            self._vocab_rows = int(vocab_rows)
            self.armed = False

        def arm_prescatter_capture(self, enabled: bool) -> None:
            self.armed = bool(enabled)

        def take_prescatter_row(self, dense):
            return dense.reshape(-1, dense.shape[-1])[-1, : self._rows]

        def take_prescatter_input(self, dense):
            return None

    class _Model:
        def __init__(self):
            self.mtp = SimpleNamespace(_mtplx_lora_targets=[])
            self._mtplx_frspec_draft_head = _StubFrspecHead(_FRSPEC_ROWS, _VOCAB)
            self._mtplx_draft_lm_head = self._mtplx_frspec_draft_head
            self._mtplx_uses_configured_draft_head = True

        def make_cache(self):
            return []

        def make_mtp_cache(self):
            entry = KVCache()
            entry.keys = mx.zeros((1, 4, kv_cap, 128), dtype=mx.bfloat16)
            entry.values = mx.zeros((1, 4, kv_cap, 128), dtype=mx.bfloat16)
            entry.offset = kv_offset
            mx.eval(entry.keys, entry.values)
            return [entry]

        def _logits(self, input_ids):
            return mx.take(target_mx, input_ids.astype(mx.int32), axis=0)

        def __call__(self, input_ids, *, cache=None, return_hidden=False, hidden_variant=None, **_kwargs):
            length = int(input_ids.shape[1])
            hidden = mx.zeros((1, length, 4), dtype=mx.float32)
            logits = self._logits(input_ids)
            return (logits, hidden) if return_hidden else logits

        def mtp_forward(
            self,
            hidden_states,
            next_token_ids,
            *,
            mtp_cache=None,
            concat_order=None,
            return_hidden=False,
            mtp_hidden_variant=None,
            position_offset=None,
        ):
            length = int(next_token_ids.shape[1])
            if mtp_cache:
                entry = mtp_cache[0]
                if entry.offset + length > entry.keys.shape[2]:
                    grow = max(256, entry.offset + length - entry.keys.shape[2])
                    pad = mx.zeros((1, 4, grow, 128), dtype=entry.keys.dtype)
                    entry.keys = mx.concatenate([entry.keys, pad], axis=2)
                    entry.values = mx.concatenate([entry.values, pad], axis=2)
                entry.offset += length
            hidden = mx.zeros((1, length, 4), dtype=mx.float32)
            logits = mx.take(draft_mx, next_token_ids.astype(mx.int32), axis=0)
            return (logits, hidden) if return_hidden else logits

        def mtp_update_cache(self, hidden_states, next_token_ids, *, mtp_cache=None, **_kwargs):
            if mtp_cache:
                entry = mtp_cache[0]
                length = int(next_token_ids.shape[1])
                if entry.offset + length > entry.keys.shape[2]:
                    grow = max(256, entry.offset + length - entry.keys.shape[2])
                    pad = mx.zeros((1, 4, grow, 128), dtype=entry.keys.dtype)
                    entry.keys = mx.concatenate([entry.keys, pad], axis=2)
                    entry.values = mx.concatenate([entry.values, pad], axis=2)
                entry.offset += length
            return hidden_states

    model = _Model()
    rt = MTPLXRuntime(
        model=model,
        tokenizer=_Tok(),
        model_path=Path("tiny-vision-pack"),
        mtp_enabled=True,
        contract=MTPContract(),
        dense_verify_default=True,
        sampled_draft_chain_default=True,
    )
    rt.qwen4_relaxed_draft_ties = True
    rt.config = {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}}
    if site is not None:
        from mtplx.kernels import launch_cuts as _lc

        def _fake_exact_step_run(rt_arg, hidden, token, cache, order, variant, position_offset, **_kw):
            if not _lc.requested("exact_draft_step"):
                return None
            site.step()
            return rt_arg.model.mtp_forward(
                hidden,
                token,
                mtp_cache=cache,
                concat_order=order,
                return_hidden=True,
                mtp_hidden_variant=variant,
                position_offset=position_offset,
            )

        rt._mtplx_native_draft_site = site
        rt._mtplx_exact_draft = SimpleNamespace(run=_fake_exact_step_run)

    def _capture(input_ids, cache=None, return_hidden=False, hidden_variant=None, capture_backend=None):
        length = int(input_ids.shape[1])
        hidden = mx.zeros((1, length, 4), dtype=mx.float32)
        logits = model._logits(input_ids)
        return (logits, hidden, {}) if return_hidden else (logits, {})

    rt.forward_ar_capture = _capture
    return rt


def _fake_proposal_chain_runner(
    *,
    site: _FakeDraftSite,
    corrupt_depth: int | None = None,
    observed_caps: list[int] | None = None,
):
    """CPU stand-in for proposal_chain.run using exact device_support/device_pick math."""
    import mlx.core as mx

    from mtplx import qwen4_draft_device_chain as sampled_chain
    from mtplx.kernels import launch_cuts

    def _run(rt, plan, hidden, token, cache, uniforms, positions, variant):
        if not launch_cuts.requested("exact_proposal_chain"):
            return None
        if getattr(rt, "_mtplx_exact_draft", None) is None:
            return None
        entry = cache[0]
        if observed_caps is not None:
            observed_caps.append(int(entry.keys.shape[2]))
        if entry.offset + len(uniforms) > entry.keys.shape[2]:
            return None
        site.step()
        rows = []
        cur_hidden = hidden
        cur_tok = token
        for depth_i, u in enumerate(uniforms):
            logits, next_hidden = rt.model.mtp_forward(
                cur_hidden,
                cur_tok,
                mtp_cache=cache,
                return_hidden=True,
                mtp_hidden_variant=variant,
            )
            support = sampled_chain.device_support(plan, logits)
            predicted = sampled_chain.device_predict(
                plan, *support, mx.array(u, dtype=mx.float32)
            )
            if corrupt_depth is not None and depth_i == corrupt_depth:
                predicted = mx.array((int(predicted.item()) + 1) % _VOCAB, dtype=mx.int32)
            rows.append((*support, predicted, next_hidden))
            cur_tok = mx.reshape(predicted, (1, 1))
            cur_hidden = next_hidden
        return rows

    return _run


def _run_generate(
    rt,
    *,
    prompt_ids=None,
    max_tokens=36,
    temperature=1.0,
    top_p=0.95,
    top_k=20,
    seed=77,
    adaptive_policy=None,
):
    from mtplx.generation import generate_mtpk
    from mtplx.sampling import SamplerConfig

    return generate_mtpk(
        rt,
        list(prompt_ids or [1, 2, 3, 4]),
        max_tokens=max_tokens,
        sampler=SamplerConfig(temperature=temperature, top_p=top_p, top_k=top_k),
        speculative_depth=3,
        mtp_history_policy="committed",
        verify_strategy="capture_commit",
        stop_token_ids=set(),
        adaptive_policy=adaptive_policy,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# 1. Default-on gate, pack geometry matrix (4B / 9B / 27B), and rollback
# ---------------------------------------------------------------------------


def test_default_on_includes_exact_draft_cuts_and_rollback_disables_them(tmp_path, monkeypatch):
    from mtplx.kernels import draft_step, launch_cuts, proposal_chain, verify_cut

    assert "exact_draft_step" in launch_cuts.DEFAULT_ON
    assert "exact_proposal_chain" in launch_cuts.DEFAULT_ON
    assert launch_cuts.requested("exact_draft_step") is True
    assert launch_cuts.requested("exact_proposal_chain") is True

    # Confirm dense Qwen3.5 verify_cut admission includes both exact draft cuts.
    seen_installers: list[str] = []
    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: False)
    rt = SimpleNamespace(dense_verify_default=True)
    verify_cut.install_hybrid(
        rt, {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}}, tmp_path
    )
    rep = launch_cuts.report()
    for name in (draft_step.CUT, proposal_chain.CUT):
        assert name in rep
        assert "the hybrid Metal kernels require a GPU" in rep[name]["declined"]
        seen_installers.append(name)
    assert len(seen_installers) == 2

    monkeypatch.setenv(launch_cuts.ENV, "0")
    assert launch_cuts.requested("exact_draft_step") is False
    assert launch_cuts.requested("exact_proposal_chain") is False

    monkeypatch.setenv(launch_cuts.ENV, "a,-exact_draft_step,-exact_proposal_chain")
    assert launch_cuts.requested("exact_draft_step") is False
    assert launch_cuts.requested("exact_proposal_chain") is False
    assert launch_cuts.requested("ranked_draft_read") is True


@pytest.mark.parametrize(
    ("hidden", "q_heads", "kv_heads", "head_dim", "dtype_name"),
    [
        (2560, 16, 4, 256, "bfloat16"),  # Qwen3.5-4B BF16
        (2560, 16, 4, 256, "float16"),   # Qwen3.5-4B FP16
        (4096, 16, 4, 256, "float16"),   # Qwen3.5-9B FP16
        (5120, 24, 4, 256, "bfloat16"),  # Qwen3.6-27B BF16
        (5120, 24, 4, 256, "float16"),   # Qwen3.8-27B FP16
    ],
)
def test_draft_step_geometry_admits_4b_9b_27b_both_dtypes(
    monkeypatch, hidden, q_heads, kv_heads, head_dim, dtype_name
):
    import mlx.core as mx
    import mlx.nn as nn

    from mtplx.dense_mrope import DenseMRopeAdapter
    from mtplx.kernels import draft_step

    dtype = getattr(mx, dtype_name)

    def _norm(dim):
        n = nn.RMSNorm(dim)
        n.set_dtype(dtype)
        return n

    rope = nn.RoPE(64, traditional=False, base=10_000_000.0)
    attn = SimpleNamespace(
        num_attention_heads=q_heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        q_proj=SimpleNamespace(weight=mx.zeros((2 * q_heads * head_dim, hidden), dtype=dtype)),
        q_norm=_norm(head_dim),
        k_norm=_norm(head_dim),
        rope=DenseMRopeAdapter(rope, axes=(11, 11, 10), role="mtp"),
    )
    layer = SimpleNamespace(is_linear=False, self_attn=attn)
    mtp = SimpleNamespace(
        layers=[layer],
        pre_fc_norm_embedding=_norm(hidden),
        pre_fc_norm_hidden=_norm(hidden),
    )
    text = SimpleNamespace(mtp=mtp)

    geom = draft_step._geometry(text)
    assert geom == (dtype, hidden, kv_heads, head_dim)


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
def test_project_descriptor_accepts_packed_ranked_rows_and_indexed_source_heads(dtype_name):
    import mlx.core as mx
    import mlx.nn as nn

    from mtplx.kernels import draft_step
    from mtplx.kernels.ranked_draft_read import _RankedDraftHead

    dtype = getattr(mx, dtype_name)
    # 1. packed_ranked_rows (e.g. 4B Opt-Quality 8-bit QuantizedLinear)
    lin = nn.Linear(256, 128, bias=False)
    lin.set_dtype(dtype)
    q_lin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8)
    desc_packed = draft_step._project_descriptor(q_lin)
    assert desc_packed is not None
    assert desc_packed[0] is q_lin and desc_packed[1] == 128

    # 2. indexed_source (e.g. 4B Opt-Speed / 27B Bare-Speed _RankedDraftHead over QuantizedEmbedding)
    emb = nn.Embedding(256, 256)
    emb.set_dtype(dtype)
    q_emb = nn.QuantizedEmbedding.from_embedding(emb, group_size=64, bits=4)
    ids = mx.arange(0, 256, 2, dtype=mx.uint32)
    ranked = _RankedDraftHead(q_emb, None, ids)
    desc_indexed = draft_step._project_descriptor(ranked)
    assert desc_indexed is not None
    assert desc_indexed[0] is q_emb and desc_indexed[1] == 128


# ---------------------------------------------------------------------------
# 2. Attention-class extent alignment and sole-owned history bucket reservation
# ---------------------------------------------------------------------------


def test_draft_extent_aligns_to_attention_class_and_preserves_small_caps():
    from mtplx.graphbank import dense_attention_class
    from mtplx.kernels import draft_step

    # Standalone 256-row tests keep exact 256 cap untouched.
    for live in (1, 128, 255, 256):
        assert draft_step._draft_extent(live, 256) == 256

    # Standard 1024-row bucket keeps a single ReplaySite key across 1..1023 (class < 1024).
    for live in (1, 16, 126, 255, 256, 257, 512, 1023):
        ext = draft_step._draft_extent(live, 1024)
        assert ext == 1023
        assert dense_attention_class(ext) == dense_attention_class(live)
    assert draft_step._draft_extent(1024, 1024) == 1024
    assert dense_attention_class(1024) == dense_attention_class(1024)

    # Larger capacities stay within each attention class without 256-row thrashing.
    cases = [
        (1025, 2048, 2048),
        (2048, 2048, 2048),
        (2049, 4096, 4095),
        (4095, 4096, 4095),
        (4096, 4096, 4096),
        (4097, 8192, 8192),
        (8192, 8192, 8192),
    ]
    for live, cap, expected in cases:
        ext = draft_step._draft_extent(live, cap)
        assert ext == expected
        assert dense_attention_class(ext) == dense_attention_class(live)


def test_reserve_draft_history_bucket_growth_preservation_and_fail_closed(monkeypatch):
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    from mtplx.kernels import draft_step

    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: True)

    # Promote default 256-row cache -> 1024 and preserve committed rows bit-for-bit.
    entry = KVCache()
    entry.keys = mx.arange(1 * 4 * 256 * 128, dtype=mx.float32).reshape(1, 4, 256, 128).astype(mx.bfloat16)
    entry.values = (mx.arange(1 * 4 * 256 * 128, dtype=mx.float32).reshape(1, 4, 256, 128) + 7.0).astype(mx.bfloat16)
    entry.offset = 126
    mx.eval(entry.keys, entry.values)
    before_k = np.array(entry.keys[:, :, :126, :].astype(mx.float32))
    before_v = np.array(entry.values[:, :, :126, :].astype(mx.float32))

    assert draft_step.reserve_draft_history([entry], 129) is True
    assert entry.keys.shape == (1, 4, 1024, 128)
    assert entry.values.shape == (1, 4, 1024, 128)
    assert entry.offset == 126
    assert np.array_equal(np.array(entry.keys[:, :, :126, :].astype(mx.float32)), before_k)
    assert np.array_equal(np.array(entry.values[:, :, :126, :].astype(mx.float32)), before_v)

    # Already sufficient: no-op and never shrinks.
    assert draft_step.reserve_draft_history([entry], 512) is False
    assert entry.keys.shape[2] == 1024

    # Bucket progression: 1024 -> 2048 -> 4096 -> 8192 -> 16384 -> 24576.
    for need, expected_cap in ((1025, 2048), (2049, 4096), (4097, 8192), (8193, 16384), (16385, 24576)):
        assert draft_step.reserve_draft_history([entry], need) is True
        assert entry.keys.shape[2] == expected_cap
    assert np.array_equal(np.array(entry.keys[:, :, :126, :].astype(mx.float32)), before_k)

    # Never shrinks an existing large cache when a shorter need arrives.
    assert draft_step.reserve_draft_history([entry], 128) is False
    assert entry.keys.shape[2] == 24576

    # Post-SessionBank trimmed cache (125 rows) promotes cleanly to 1024.
    trimmed = KVCache()
    trimmed.keys = mx.ones((1, 4, 125, 128), dtype=mx.bfloat16)
    trimmed.values = mx.full((1, 4, 125, 128), 2.0, dtype=mx.bfloat16)
    trimmed.offset = 125
    mx.eval(trimmed.keys, trimmed.values)
    assert draft_step.reserve_draft_history([trimmed], 128) is True
    assert trimmed.keys.shape[2] == 1024

    # Fail closed when borrowed (extra reference held).
    borrowed_entry = KVCache()
    borrowed_entry.keys = mx.zeros((1, 4, 256, 128), dtype=mx.bfloat16)
    borrowed_entry.values = mx.zeros((1, 4, 256, 128), dtype=mx.bfloat16)
    borrowed_entry.offset = 10
    mx.eval(borrowed_entry.keys, borrowed_entry.values)
    held_ref = borrowed_entry.keys
    assert draft_step.reserve_draft_history([borrowed_entry], 20) is False
    assert borrowed_entry.keys is held_ref and borrowed_entry.keys.shape[2] == 256

    # Fail closed under memory pressure (_room_for False).
    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: False)
    low_mem = KVCache()
    low_mem.keys = mx.zeros((1, 4, 256, 128), dtype=mx.bfloat16)
    low_mem.values = mx.zeros((1, 4, 256, 128), dtype=mx.bfloat16)
    low_mem.offset = 10
    mx.eval(low_mem.keys, low_mem.values)
    assert draft_step.reserve_draft_history([low_mem], 20) is False
    assert low_mem.keys.shape[2] == 256

    # Non-KVCache or multi-layer caches return False without touching them.
    assert draft_step.reserve_draft_history([], 10) is False
    assert draft_step.reserve_draft_history([low_mem, trimmed], 10) is False


# ---------------------------------------------------------------------------
# 3. Genuine image M-RoPE (DenseMRopeAdapter) preservation & bit-exact CPU parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
def test_dense_mrope_text_and_image_shift_share_binding_and_match_eager(tmp_path, monkeypatch, dtype_name):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.cache import KVCache

    from mtplx.dense_mrope import DenseMRopeAdapter, DenseMRopeState, dense_mrope_scope
    from mtplx.frspec_draft import _full_vocab_head
    from mtplx.kernels import draft_step, launch_cuts, proposal_chain
    from mtplx.kernels.first_use import ProofCache
    from mtplx.mtp_patch import MTPContract
    from mtplx.qwen4_draft_device_chain import SampledChainPlan
    from mtplx.runtime import MTPLXRuntime
    from tests.a3b_tiny_synth import tiny_model_with_draft_head

    dtype = getattr(mx, dtype_name)
    monkeypatch.setattr(draft_step, "device_threadgroup_cap", lambda: 1024)
    # Keep fused Metal-only sub-kernels off on CPU so pure-MLX draft_step.program
    # and proposal_chain._body execute the exact M-RoPE shift and K20 algebra on CPU.
    monkeypatch.setenv(launch_cuts.ENV, "exact_draft_step,exact_proposal_chain,expert_block")

    model = tiny_model_with_draft_head(
        tmp_path, hidden_size=256, head_dim=128, num_attention_heads=8, num_key_value_heads=1
    )
    text = model.language_model

    class _DenseSwiGLUMLP(nn.Module):
        def __init__(self, dim: int, inter: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(dim, inter, bias=False)
            self.up_proj = nn.Linear(dim, inter, bias=False)
            self.down_proj = nn.Linear(inter, dim, bias=False)

        def __call__(self, x):
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    # Real dense Qwen3.5/3.6/3.8 packs use a dense SwiGLU MLP on the MTP layer.
    text.mtp.layers[0].mlp = _DenseSwiGLUMLP(256, 512)
    model.set_dtype(dtype)
    # Wrap MTP rope with the real DenseMRopeAdapter used on vision models.
    mtp_attn = text.mtp.layers[0].self_attn
    mtp_attn.rope = DenseMRopeAdapter(mtp_attn.rope, axes=(11, 11, 10), role="mtp")
    linear = nn.Linear(256, 128, bias=False)
    linear.set_dtype(dtype)
    wrapper = _full_vocab_head(
        nn.QuantizedLinear.from_linear(linear, group_size=64, bits=4),
        mx.arange(0, 256, 2, dtype=mx.uint32),
        256,
    )
    text._mtplx_draft_lm_head = wrapper
    text._mtplx_frspec_draft_head = wrapper
    rt = MTPLXRuntime(model=model, tokenizer=None, model_path=tmp_path, mtp_enabled=True, contract=MTPContract())

    geometry = draft_step._geometry(text)
    assert geometry is not None
    step = draft_step.Step(text, geometry, ProofCache(None, None))
    rt._mtplx_exact_draft = step

    hidden = mx.random.normal((1, 1, 256), key=mx.random.key(11)).astype(dtype)
    token = mx.array([[5]], dtype=mx.int32)
    keys0 = mx.random.normal((1, 1, 256, 128), key=mx.random.key(12)).astype(dtype)
    vals0 = mx.random.normal((1, 1, 256, 128), key=mx.random.key(13)).astype(dtype)
    mx.eval(hidden, token, keys0, vals0)

    def _mk_cache(offset: int = 126):
        c = KVCache()
        c.keys = mx.array(keys0)
        c.values = mx.array(vals0)
        c.offset = offset
        mx.eval(c.keys, c.values)
        return c

    # (a) Text vs image shift (delta = -42) produce identical Step.binding contract
    #     and only shift the runtime int32 rotary origin.
    c_text = _mk_cache(126)
    bound_text = step.binding(rt, hidden, token, [c_text], None, draft_step.CUT)
    assert bound_text is not None
    _, head_t, proj_t, compact_t, cap_t, origin_text = bound_text
    assert origin_text == 126

    # Build real DenseMRopeState with 126 prompt tokens and delta = -42 (typical image prompt).
    prompt_pos_np = np.zeros((3, 126), dtype=np.int32)
    for i in range(126):
        prompt_pos_np[:, i] = i
    # Token 10 uses distinct (t, h, w) coordinates to test separate-axes decline too.
    prompt_pos_np[0, 10] = 5
    prompt_pos_np[1, 10] = 12
    prompt_pos_np[2, 10] = 19
    mrope_state = DenseMRopeState(prompt_pos_np, delta=-42)

    with dense_mrope_scope(mrope_state):
        c_img = _mk_cache(126)
        bound_img = step.binding(rt, hidden, token, [c_img], None, draft_step.CUT)
        assert bound_img is not None
        _, head_i, proj_i, compact_i, cap_i, origin_img = bound_img
        assert origin_img == 126 - 42
        assert (head_i is head_t) and (proj_i is proj_t) and (compact_i == compact_t) and (cap_i == cap_t)

        # Bit-exact CPU comparison of draft_step.program vs eager model.mtp_forward under image M-RoPE!
        eager_cache = _mk_cache(126)
        eager_logits, eager_hidden = model.mtp_forward(
            hidden,
            token,
            mtp_cache=[eager_cache],
            return_hidden=True,
            mtp_hidden_variant=rt.contract.hidden_variant,
            concat_order=rt.contract.concat_order,
        )
        extent = draft_step._draft_extent(127, 256)
        prog_out = draft_step.program(
            text,
            hidden,
            token,
            c_img.keys,
            c_img.values,
            mx.array(126, mx.int32),
            mx.array(origin_img, mx.int32),
            extent=extent,
            order=rt.contract.concat_order,
            variant=rt.contract.hidden_variant,
            table=step.table,
            project=proj_i,
        )
        mx.eval(eager_logits, eager_hidden, eager_cache.keys, eager_cache.values, *prog_out)
        prog_compact, prog_hidden, prog_k, prog_v, prog_post = prog_out
        eager_compact = wrapper.expand_logits(prog_compact, prog_post)
        mx.eval(eager_compact)
        assert launch_cuts.bits_equal(eager_compact, eager_logits)
        assert launch_cuts.bits_equal(prog_hidden, eager_hidden)
        assert launch_cuts.bits_equal(prog_k[:, :, :127, :], eager_cache.keys[:, :, :127, :])
        assert launch_cuts.bits_equal(prog_v[:, :, :127, :], eager_cache.values[:, :, :127, :])

        # Proposal chain 3-step CPU parity under image M-RoPE shift!
        wrapper.arm_prescatter_capture(True)
        plan = SampledChainPlan(wrapper, np.asarray(wrapper._ids), wrapper._ids, 128, 256, 8, 1.0, 0.95)
        uniforms = [0.25, 0.55, 0.85]
        chain_cache = _mk_cache(126)
        extents = tuple(draft_step._draft_extent(126 + j + 1, 256) for j in range(3))
        chain_body = proposal_chain._body(
            step, plan, proj_i, extents, rt.contract.concat_order, rt.contract.hidden_variant
        )
        chain_out = chain_body(
            hidden,
            token,
            chain_cache.keys,
            chain_cache.values,
            mx.array(126, mx.int32),
            mx.array(origin_img, mx.int32),
            mx.array(uniforms, mx.float32),
            plan.ids_mx,
        )
        mx.eval(*chain_out)
        from mtplx import qwen4_draft_device_chain as sampling

        ref_cache = _mk_cache(126)
        ref_h, ref_t = hidden, token
        for j, u in enumerate(uniforms):
            rl, rh = model.mtp_forward(
                ref_h,
                ref_t,
                mtp_cache=[ref_cache],
                return_hidden=True,
                mtp_hidden_variant=rt.contract.hidden_variant,
                concat_order=rt.contract.concat_order,
            )
            sup = sampling.device_support(plan, rl)
            pred = sampling.device_predict(plan, *sup, mx.array(u, dtype=mx.float32)).reshape(1, 1).astype(mx.int32)
            mx.eval(*sup, pred, rh)
            got = chain_out[j * 5 : (j + 1) * 5]
            assert all(launch_cuts.bits_equal(a, b) for a, b in zip(got, (*sup, pred, rh)))
            ref_h = rh
            ref_t = pred
        assert launch_cuts.bits_equal(chain_out[-2][:, :, :129, :], ref_cache.keys[:, :, :129, :])
        assert launch_cuts.bits_equal(chain_out[-1][:, :, :129, :], ref_cache.values[:, :, :129, :])

        # (b) Separate (t, h, w) image axis row declines cleanly!
        c_axes = _mk_cache(10)
        assert step.binding(rt, hidden, token, [c_axes], None, draft_step.CUT) is None
        assert launch_cuts.report()[draft_step.CUT]["declined"]["image row uses separate rotary axes"] >= 1

        # (c) Crossing from a uniform prompt row into a separate-axis row mid-round declines proposal_chain!
        monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
        c_cross = _mk_cache(9)
        assert proposal_chain.run(rt, plan, hidden, token, [c_cross], uniforms, [None, None, None], None) is None
        assert (
            launch_cuts.report()[proposal_chain.CUT]["declined"]["image rotary axes change within this round"]
            >= 1
        )

    # (d) Exact split of "draft history growth" vs "draft inputs or element type" in Step.binding.
    c_full = _mk_cache(256)
    assert step.binding(rt, hidden, token, [c_full], None, draft_step.CUT) is None
    assert launch_cuts.report()[draft_step.CUT]["declined"]["draft history growth"] >= 1


# ---------------------------------------------------------------------------
# 4. End-to-end generate_mtpk CPU lifecycle, honesty, rollback, policy & greedy
# ---------------------------------------------------------------------------


def test_generate_mtpk_sampled_chain_cold_start_then_native_and_warm_100pct(monkeypatch):
    from mtplx.kernels import draft_step, launch_cuts, proposal_chain

    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: True)

    # Baseline with launch cuts disabled: establishes exact reference tokens for seed=77.
    monkeypatch.setenv(launch_cuts.ENV, "0")
    rt_base = _make_generation_runtime(site=None)
    base_res = _run_generate(rt_base, max_tokens=36, seed=77)
    assert base_res.stats.draft_native_rounds == 0
    assert base_res.stats.draft_native_pct == 0.0
    assert base_res.stats.decline_counters.get("sampled_chain_eager", 0) == base_res.stats.draft_total_rounds

    # Default env (MTPLX_* clean): exact_proposal_chain + exact_draft_step ON by default.
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    site = _FakeDraftSite(schedule=["warming", "warming", "recording", "recording", "verifying"])
    rt = _make_generation_runtime(site=site, kv_cap=256, kv_offset=0)
    observed_caps: list[int] = []
    monkeypatch.setattr(
        proposal_chain,
        "run",
        _fake_proposal_chain_runner(site=site, observed_caps=observed_caps),
    )

    # Turn 1 (cold start: 5 lifecycle rounds, rest live native).
    res1 = _run_generate(rt, max_tokens=36, seed=77)
    assert list(res1.tokens) == list(base_res.tokens)
    assert observed_caps and all(cap == 1024 for cap in observed_caps)
    s1 = res1.stats
    assert s1.draft_total_rounds > 5
    assert s1.draft_native_rounds == s1.draft_total_rounds - 5
    assert s1.decline_counters.get("sampled_chain_eager", 0) == 0
    assert s1.decline_counters.get("exact_proposal_chain_non_native", 0) == 0
    assert s1.decline_counters.get("native_site:warming") == 2
    assert s1.decline_counters.get("native_site:recording") == 2
    assert s1.decline_counters.get("native_site:verifying") == 1
    assert s1.v3_runtime_receipt["draft_site_lifecycle"] == {
        "warming": 2,
        "recording": 2,
        "verifying": 1,
    }
    assert site.counters["native_calls"] == s1.draft_native_rounds

    # Turn 2 (warm site, trimmed 125-row SessionBank-like cache -> promoted to 1024, 100% native!).
    observed_caps.clear()
    rt_warm = _make_generation_runtime(site=site, kv_cap=125, kv_offset=120)
    res2 = _run_generate(rt_warm, max_tokens=30, seed=78)
    s2 = res2.stats
    assert observed_caps and all(cap == 1024 for cap in observed_caps)
    assert s2.draft_total_rounds > 0
    assert s2.draft_native_rounds == s2.draft_total_rounds
    assert s2.draft_native_pct == 100.0
    assert {k: v for k, v in s2.decline_counters.items() if not k.startswith("eager:")} == {}
    assert "draft_site_lifecycle" not in s2.v3_runtime_receipt


def test_generate_mtpk_surfaces_site_refusal_and_never_masks_partial_eager_steps(monkeypatch):
    from mtplx.kernels import draft_step, proposal_chain

    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: True)

    # (a) Real site refusal surfaces explicitly as native_site:refused:mismatch.
    site_ref = _FakeDraftSite(schedule=["refused:mismatch"] * 50)
    rt_ref = _make_generation_runtime(site=site_ref)
    monkeypatch.setattr(proposal_chain, "run", _fake_proposal_chain_runner(site=site_ref))
    res_ref = _run_generate(rt_ref, prompt_ids=[1, 2, 3], max_tokens=16, seed=12)
    assert res_ref.stats.draft_native_rounds == 0
    assert res_ref.stats.draft_native_pct == 0.0
    assert (
        res_ref.stats.decline_counters.get("native_site:refused:mismatch")
        == res_ref.stats.draft_total_rounds
    )
    assert res_ref.stats.decline_counters.get("sampled_chain_eager", 0) == 0

    # (b) Partial-step eager decline: proposal_chain returns None; depth 0 touches qwen35.draft
    #     (warming) while depths 1 & 2 stay eager -> MUST NOT be masked as native_site:warming!
    site_partial = _FakeDraftSite(schedule=["warming"] * 50)
    rt_partial = _make_generation_runtime(site=site_partial)
    rt_partial._mtplx_exact_draft = SimpleNamespace(run=lambda *a, **kw: None)
    monkeypatch.setattr(proposal_chain, "run", lambda *args, **kwargs: None)
    orig_draft_mtp = rt_partial.draft_mtp
    call_idx = {"n": 0}

    def _partial_draft_mtp(*args, **kwargs):
        if call_idx["n"] % 3 == 0:
            site_partial.step()
        call_idx["n"] += 1
        return orig_draft_mtp(*args, **kwargs)

    monkeypatch.setattr(rt_partial, "draft_mtp", _partial_draft_mtp)
    res_partial = _run_generate(rt_partial, prompt_ids=[1, 2, 3], max_tokens=16, seed=13)
    assert res_partial.stats.draft_native_rounds == 0
    # Rounds where all depths hit site vs partial depths: partial depth-3 rounds MUST NOT be
    # masked as native_site:warming.
    assert res_partial.stats.decline_counters.get("exact_draft_step_non_native", 0) >= 1
    assert res_partial.stats.decline_counters.get("native_site:warming", 0) < res_partial.stats.draft_total_rounds


def test_generate_mtpk_mid_chain_cut_rolls_back_and_final_depth_tie_does_not_cut(monkeypatch):
    from mtplx.kernels import draft_step, launch_cuts, proposal_chain

    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: True)

    # Exact serial reference tokens for seed=91.
    monkeypatch.setenv(launch_cuts.ENV, "0")
    ref = _run_generate(_make_generation_runtime(site=None), prompt_ids=[2, 4, 6], max_tokens=20, seed=91)
    monkeypatch.delenv(launch_cuts.ENV, raising=False)

    # (a) Mid-chain mismatch at depth 0 -> genuine cut + rollback + serial tail matching reference!
    site_cut = _FakeDraftSite()
    rt_cut = _make_generation_runtime(site=site_cut)
    monkeypatch.setattr(
        proposal_chain,
        "run",
        _fake_proposal_chain_runner(site=site_cut, corrupt_depth=0),
    )
    res_cut = _run_generate(rt_cut, prompt_ids=[2, 4, 6], max_tokens=20, seed=91)
    assert list(res_cut.tokens) == list(ref.tokens)
    # Every multi-depth proposal_chain round cuts + rolls back; any trailing 1-token round
    # runs exact_draft_step natively.
    assert res_cut.stats.decline_counters.get("exact_proposal_chain_cut_serial_tail", 0) >= 5
    assert res_cut.stats.decline_counters.get("sampled_chain_eager", 0) == 0

    # (b) Final-depth mismatch at depth 2 (no later depth consumes it) -> NO cut, stays 100% native!
    site_last = _FakeDraftSite()
    rt_last = _make_generation_runtime(site=site_last)
    monkeypatch.setattr(
        proposal_chain,
        "run",
        _fake_proposal_chain_runner(site=site_last, corrupt_depth=2),
    )
    res_last = _run_generate(rt_last, prompt_ids=[2, 4, 6], max_tokens=20, seed=91)
    assert list(res_last.tokens) == list(ref.tokens)
    assert res_last.stats.draft_native_pct == 100.0
    assert {k: v for k, v in res_last.stats.decline_counters.items() if not k.startswith("eager:")} == {}


def test_generate_mtpk_expected_value_policy_early_stop_rolls_back_and_stays_native(monkeypatch):
    from mtplx.kernels import draft_step, proposal_chain

    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: True)

    class _StopAtDepth2Policy:
        name = "expected_value"
        min_depth = 1
        max_depth = 3
        current_depth = 3
        min_draft_depth = 1

        def select_depth(self, *, max_depth: int, **_kwargs):
            return int(max_depth), {"policy": "expected_value", "selected_depth": int(max_depth)}

        def should_continue_after_draft(self, *, drafted_depth: int, max_depth: int, draft_metrics=None):
            return {"continue": drafted_depth < 2, "drafted_depth": drafted_depth}

        def observe(self, **_kwargs):
            return {"policy": "expected_value", "current_depth": self.current_depth}

        def observe_round(self, **_kwargs):
            return None

        def update(self, **_kwargs):
            return None

        def snapshot(self):
            return {"policy": "expected_value", "current_depth": self.current_depth}

    site = _FakeDraftSite()
    rt = _make_generation_runtime(site=site)
    monkeypatch.setattr(proposal_chain, "run", _fake_proposal_chain_runner(site=site))
    res = _run_generate(
        rt,
        prompt_ids=[3, 5, 7],
        max_tokens=16,
        seed=44,
        adaptive_policy=_StopAtDepth2Policy(),
    )
    assert res.stats.draft_total_rounds > 0
    assert res.stats.draft_native_pct == 100.0
    assert {k: v for k, v in res.stats.decline_counters.items() if not k.startswith("eager:")} == {}


def test_generate_mtpk_greedy_with_expected_value_policy_tracks_exact_draft_step(monkeypatch):
    from mtplx.kernels import draft_step

    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: True)

    class _KeepGoingPolicy:
        name = "expected_value"
        min_depth = 1
        max_depth = 3
        current_depth = 3
        min_draft_depth = 1

        def select_depth(self, *, max_depth: int, **_kwargs):
            return int(max_depth), {"policy": "expected_value", "selected_depth": int(max_depth)}

        def should_continue_after_draft(self, *, drafted_depth: int, max_depth: int, draft_metrics=None):
            return {"continue": drafted_depth < max_depth, "drafted_depth": drafted_depth}

        def observe(self, **_kwargs):
            return {"policy": "expected_value", "current_depth": self.current_depth}

        def observe_round(self, **_kwargs):
            return None

        def update(self, **_kwargs):
            return None

        def snapshot(self):
            return {"policy": "expected_value", "current_depth": self.current_depth}

    # 3 warming calls on round 1 (depth 3), then all live native calls.
    site = _FakeDraftSite(schedule=["warming", "warming", "warming"])
    rt = _make_generation_runtime(site=site, kv_cap=256)
    rt._mtplx_exact_draft = SimpleNamespace(run=lambda *a, **kw: None)
    orig_draft_mtp = rt.draft_mtp
    seen_caps: list[int] = []

    def _native_step_draft_mtp(*args, **kwargs):
        mtp_cache = kwargs.get("mtp_cache")
        if mtp_cache:
            seen_caps.append(int(mtp_cache[0].keys.shape[2]))
        site.step()
        return orig_draft_mtp(*args, **kwargs)

    monkeypatch.setattr(rt, "draft_mtp", _native_step_draft_mtp)
    res = _run_generate(
        rt,
        prompt_ids=[1, 2, 3, 4],
        max_tokens=20,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        adaptive_policy=_KeepGoingPolicy(),
        seed=5,
    )
    s = res.stats
    assert seen_caps and all(cap == 1024 for cap in seen_caps)
    assert s.draft_total_rounds > 1
    assert s.draft_native_rounds == s.draft_total_rounds - 1
    assert {k: v for k, v in s.decline_counters.items() if not k.startswith("eager:")} == {
        "native_site:warming": 1
    }
    assert s.v3_runtime_receipt["draft_site_lifecycle"] == {"warming": 3}
