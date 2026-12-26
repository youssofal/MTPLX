"""Isolated offline CPU tests for default-on native drafting on dense vision packs.

Never mutates the global MLX default device at import time; every test scopes
and restores ``mx.default_device()`` to CPU inside an explicit fixture.
No real model weights, Metal GPU execution, fans, network, or live services.
"""

from __future__ import annotations

import random
import sys
from collections import Counter
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.cache import KVCache

from mtplx import qwen4_draft_device_chain as sampling
from mtplx.dense_mrope import DenseMRopeAdapter, DenseMRopeState, dense_mrope_scope
from mtplx.engine import runtime as engine_runtime
from mtplx.frspec_draft import _full_vocab_head
from mtplx.generation import generate_mtpk
from mtplx.graphbank import dense_attention_class, stepped_size
from mtplx.kernels import draft_step, launch_cuts, proposal_chain, verify_cut
from mtplx.kernels.first_use import ProofCache
from mtplx.kernels.ranked_draft_read import _RankedDraftHead
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from mtplx.sampling import SamplerConfig
from tests import test_qwen4_draft_device_chain as q4
from tests.a3b_tiny_synth import assert_bit_equal, tiny_model_with_draft_head

_FRSPEC_ROWS = q4.VOCAB - 4


@pytest.fixture(autouse=True)
def _scoped_cpu_env(monkeypatch):
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    for var in (
        "MTPLX_QWEN4_LAUNCH_CUTS", "MTPLX_DROP_EVENTS",
        "MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN", "MTPLX_QWEN4_DRAFT_CHAIN_PIPELINE",
        "MTPLX_QWEN4_DRAFT_INPLACE_WAIT",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "1")
    monkeypatch.setenv("MTPLX_OVERDRIVE_FORBID_LIVE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def _forbid_metal_gate():
        raise AssertionError("CPU draft tests must not invoke Metal gate kernel")

    monkeypatch.setattr(draft_step, "_gate", _forbid_metal_gate)
    try:
        yield mx
    finally:
        mx.set_default_device(previous)


def _kv(cap: int, offset: int, *, heads: int = 4, dim: int = 128, dtype=mx.bfloat16, keys=None, values=None):
    entry = KVCache()
    entry.keys = mx.zeros((1, heads, cap, dim), dtype=dtype) if keys is None else mx.array(keys)
    entry.values = mx.zeros((1, heads, cap, dim), dtype=dtype) if values is None else mx.array(values)
    entry.offset = offset
    mx.eval(entry.keys, entry.values)
    return entry


def _advance_kv(mtp_cache, length: int) -> None:
    if not mtp_cache:
        return
    entry = mtp_cache[0]
    if entry.offset + length > entry.keys.shape[2]:
        pad = mx.zeros((1, 4, max(256, entry.offset + length - entry.keys.shape[2]), 128), dtype=entry.keys.dtype)
        entry.keys = mx.concatenate([entry.keys, pad], axis=2)
        entry.values = mx.concatenate([entry.values, pad], axis=2)
    entry.offset += length


def _sole_owned_or_decline(entry, cut: str) -> bool:
    """Mirror draft_step.Step.binding's sole-ownership guard on KVCache arrays."""
    if sys.getrefcount(entry.keys) > 2 or sys.getrefcount(entry.values) > 2:
        launch_cuts.declined(cut, "draft history arrays are borrowed")
        return False
    return True


def _draft_declines(stats) -> dict[str, int]:
    """Draft-side declines only (excludes verify-only eager/permanent_eager entries)."""
    return {k: v for k, v in stats.decline_counters.items() if not k.startswith("eager:") and k != "permanent_eager"}


class _FakeDraftSite:
    """Minimal ReplaySite stand-in for offline CPU tests of generation.py."""

    def __init__(self, schedule: list[str] | None = None) -> None:
        self.schedule = list(schedule or [])
        self.counters: dict[str, object] = {"calls": 0, "native": 0, "native_calls": 0, "fallback": Counter()}

    def step(self) -> bool:
        action = self.schedule.pop(0) if self.schedule else "native"
        self.counters["calls"] = int(self.counters["calls"]) + 1
        if action == "native":
            self.counters["native"] = int(self.counters["native"]) + 1
            self.counters["native_calls"] = int(self.counters["native_calls"]) + 1
            return True
        self.counters["fallback"][action] += 1
        return False

    def snapshot(self) -> dict[str, object]:
        return {k: (dict(v) if k == "fallback" else int(v)) for k, v in self.counters.items()}

    def report(self, *, since: dict[str, object] | None = None) -> dict[str, object]:
        base = since or {}
        base_fb = base.get("fallback") or {}
        fb = {k: int(v) - int(base_fb.get(k, 0)) for k, v in self.counters["fallback"].items() if int(v) > int(base_fb.get(k, 0))}
        return {
            "site": "qwen35.draft",
            "calls": int(self.counters["calls"]) - int(base.get("calls", 0)),
            "native": int(self.counters["native"]) - int(base.get("native", 0)),
            "native_calls": int(self.counters["native_calls"]) - int(base.get("native_calls", 0)),
            "fallback": fb,
        }


class _StubEVPolicy:
    name, min_depth, max_depth, current_depth, min_draft_depth = "expected_value", 1, 3, 3, 1

    def __init__(self, *, stop_at: int | None = None) -> None:
        self._stop_at = stop_at

    def select_depth(self, *, max_depth: int, **_kw):
        return int(max_depth), {"policy": self.name, "selected_depth": int(max_depth)}

    def should_continue_after_draft(self, *, drafted_depth: int, max_depth: int, draft_metrics=None):
        return {"continue": drafted_depth < (max_depth if self._stop_at is None else self._stop_at), "drafted_depth": drafted_depth}

    def observe(self, **_kw):
        return {"policy": self.name, "current_depth": self.current_depth}

    def observe_round(self, **_kw):
        return None

    def update(self, **_kw):
        return None

    def snapshot(self):
        return {"policy": self.name, "current_depth": self.current_depth}


def _make_runtime(
    *, site: _FakeDraftSite | None = None, kv_cap: int = 256, kv_offset: int = 0,
    observed_step_caps: list[int] | None = None, partial_step_mod: int | None = None,
):
    """Reuse q4._runtime() with an honest float32 nn.Module trunk, compact FR-Spec head, and KVCache."""
    rt = q4._runtime()
    model = rt.model
    trunk = nn.Module()
    trunk.embed_tokens = nn.Embedding(q4.VOCAB, q4.VOCAB)
    model.model = trunk

    head = q4._StubHead(np.arange(_FRSPEC_ROWS, dtype=np.int32), q4.VOCAB)
    head._rows = _FRSPEC_ROWS
    head.take_prescatter_row = lambda dense: dense.reshape(-1, dense.shape[-1])[-1, :_FRSPEC_ROWS]
    head.take_prescatter_input = lambda dense: None
    model._mtplx_frspec_draft_head = model._mtplx_draft_lm_head = head
    model._mtplx_uses_configured_draft_head = True
    model.make_mtp_cache = lambda: [_kv(kv_cap, kv_offset)]

    tail_mask = mx.array([0.0] * _FRSPEC_ROWS + [-1e9] * (q4.VOCAB - _FRSPEC_ROWS), dtype=mx.float32)
    orig_mtp_forward = model.mtp_forward

    def _mtp_forward(hidden_states, next_token_ids, *, mtp_cache=None, return_hidden=False, **kw):
        _advance_kv(mtp_cache, int(next_token_ids.shape[1]))
        out = orig_mtp_forward(hidden_states, next_token_ids, mtp_cache=mtp_cache, return_hidden=return_hidden, **kw)
        return (out[0] + tail_mask, out[1]) if return_hidden else (out + tail_mask)

    model.mtp_forward = _mtp_forward
    model.mtp_update_cache = lambda h, ids, *, mtp_cache=None, **_kw: (_advance_kv(mtp_cache, int(ids.shape[1])), h)[1]
    rt.dense_verify_default = True
    rt.sampled_draft_chain_default = True
    rt.config = {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}}

    if site is not None:
        calls = [0]

        def _step(rt_arg, hidden, token, cache, order, variant, position_offset, **_kw):
            if not launch_cuts.requested(draft_step.CUT):
                return None
            if cache:
                if observed_step_caps is not None:
                    observed_step_caps.append(int(cache[0].keys.shape[2]))
                if not _sole_owned_or_decline(cache[0], draft_step.CUT):
                    return None
            idx = calls[0]
            calls[0] += 1
            if partial_step_mod is not None:
                if idx % partial_step_mod == 0:
                    site.step()
                return None
            site.step()
            return rt_arg.model.mtp_forward(
                hidden, token, mtp_cache=cache, concat_order=order, return_hidden=True,
                mtp_hidden_variant=variant, position_offset=position_offset,
            )

        rt._mtplx_native_draft_site = site
        rt._mtplx_exact_draft = SimpleNamespace(run=_step)
    return rt


def _proposal_chain_runner(*, site: _FakeDraftSite, corrupt_depth: int | None = None, observed_caps: list[int] | None = None):
    def _run(rt, plan, hidden, token, cache, uniforms, positions, variant):
        if not launch_cuts.requested(proposal_chain.CUT) or getattr(rt, "_mtplx_exact_draft", None) is None:
            return None
        entry = cache[0]
        if observed_caps is not None:
            observed_caps.append(int(entry.keys.shape[2]))
        if not _sole_owned_or_decline(entry, proposal_chain.CUT):
            return None
        if entry.offset + len(uniforms) > entry.keys.shape[2]:
            launch_cuts.declined(proposal_chain.CUT, "the proposal chain crosses a history allocation")
            return None
        site.step()
        rows, cur_hidden, cur_tok = [], hidden, token
        for depth_i, u in enumerate(uniforms):
            logits, next_hidden = rt.model.mtp_forward(cur_hidden, cur_tok, mtp_cache=cache, return_hidden=True, mtp_hidden_variant=variant)
            support = sampling.device_support(plan, logits)
            predicted = sampling.device_predict(plan, *support, mx.array(u, dtype=mx.float32))
            if corrupt_depth is not None and depth_i == corrupt_depth:
                predicted = mx.array((int(predicted.item()) + 1) % q4.VOCAB, dtype=mx.int32)
            rows.append((*support, predicted, next_hidden))
            cur_tok, cur_hidden = mx.reshape(predicted, (1, 1)), next_hidden
        return rows

    return _run


def _run_generate(rt, *, prompt_ids=None, max_tokens=36, temperature=1.0, top_p=0.95, top_k=20, seed=77, adaptive_policy=None):
    return generate_mtpk(
        rt, list(prompt_ids or [1, 2, 3, 4]), max_tokens=max_tokens,
        sampler=SamplerConfig(temperature=temperature, top_p=top_p, top_k=top_k),
        speculative_depth=3, mtp_history_policy="committed", verify_strategy="capture_commit",
        stop_token_ids=set(), adaptive_policy=adaptive_policy, seed=seed,
    )


def test_default_on_hybrid_install_and_rollback(tmp_path, monkeypatch):
    launch_cuts.load_all()
    for cut in (draft_step.CUT, proposal_chain.CUT):
        assert cut in launch_cuts.DEFAULT_ON and launch_cuts.requested(cut) is True

    verify_cut.install_hybrid(
        SimpleNamespace(dense_verify_default=True),
        {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}},
        tmp_path,
    )
    rep = launch_cuts.report()
    for cut in (draft_step.CUT, proposal_chain.CUT):
        assert "the hybrid Metal kernels require a GPU" in rep[cut]["declined"]

    for val in ("0", "a,-exact_draft_step,-exact_proposal_chain"):
        monkeypatch.setenv(launch_cuts.ENV, val)
        assert not launch_cuts.requested(draft_step.CUT) and not launch_cuts.requested(proposal_chain.CUT)
    assert launch_cuts.requested("ranked_draft_read") is True


@pytest.mark.parametrize(
    ("hidden", "q_heads", "kv_heads", "head_dim", "dtype"),
    [
        (2560, 16, 4, 256, mx.bfloat16),  # Qwen3.5-4B BF16
        (2560, 16, 4, 256, mx.float16),   # Qwen3.5-4B FP16
        (4096, 16, 4, 256, mx.float16),   # Qwen3.5-9B FP16
        (5120, 24, 4, 256, mx.bfloat16),  # Qwen3.6-27B BF16
        (5120, 24, 4, 256, mx.float16),   # Qwen3.8-27B FP16
    ],
)
def test_draft_step_geometry_admits_4b_9b_27b_both_dtypes(hidden, q_heads, kv_heads, head_dim, dtype):
    def _norm(dim):
        n = nn.RMSNorm(dim)
        n.set_dtype(dtype)
        return n

    attn = SimpleNamespace(
        num_attention_heads=q_heads, num_key_value_heads=kv_heads, head_dim=head_dim,
        q_proj=SimpleNamespace(weight=mx.zeros((2 * q_heads * head_dim, hidden), dtype=dtype)),
        q_norm=_norm(head_dim), k_norm=_norm(head_dim),
        rope=DenseMRopeAdapter(nn.RoPE(64, traditional=False, base=10_000_000.0), axes=(11, 11, 10), role="mtp"),
    )
    text = SimpleNamespace(mtp=SimpleNamespace(
        layers=[SimpleNamespace(is_linear=False, self_attn=attn)],
        pre_fc_norm_embedding=_norm(hidden), pre_fc_norm_hidden=_norm(hidden),
    ))
    assert draft_step._geometry(text) == (dtype, hidden, kv_heads, head_dim)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_project_descriptor_accepts_packed_ranked_rows_and_indexed_source_heads(dtype):
    lin = nn.Linear(256, 128, bias=False)
    lin.set_dtype(dtype)
    q_lin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8)
    assert draft_step._project_descriptor(q_lin)[:2] == (q_lin, 128)

    emb = nn.Embedding(256, 256)
    emb.set_dtype(dtype)
    q_emb = nn.QuantizedEmbedding.from_embedding(emb, group_size=64, bits=4)
    ranked = _RankedDraftHead(q_emb, None, mx.arange(0, 256, 2, dtype=mx.uint32))
    assert draft_step._project_descriptor(ranked)[:2] == (q_emb, 128)


def test_draft_extent_and_reserve_draft_history(monkeypatch):
    for live in (1, 128, 255, 256):
        assert draft_step._draft_extent(live, 256) == 256
    for live in (1, 16, 126, 255, 256, 257, 512, 1023):
        ext = draft_step._draft_extent(live, 4096)
        assert ext == 1023 and dense_attention_class(ext) == dense_attention_class(live)
    for live, cap, expected in (
        (1025, 4096, 4095), (4095, 4096, 4095), (4097, 8192, 8192), (8192, 8192, 8192), (8193, 12288, 12288),
        (12289, 16384, 16383), (16383, 16384, 16383), (16385, 20480, 20480), (32768, 32768, 32768), (32769, 36864, 36864),
        (1025, 1280, 1280), (1024, 1024, 1024), (4096, 4096, 4096),  # no room to grow: what the library gave
        (3000, 12288, 4095), (6000, 20480, 8192), (12000, 32768, 16383), (700, 8192, 1023),  # cut, and kept its longer history
    ):
        ext = draft_step._draft_extent(live, cap)
        assert ext == expected and dense_attention_class(ext) == dense_attention_class(live)

    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: True)
    k0 = mx.arange(1 * 4 * 256 * 128, dtype=mx.float32).reshape(1, 4, 256, 128).astype(mx.bfloat16)
    v0 = (mx.arange(1 * 4 * 256 * 128, dtype=mx.float32).reshape(1, 4, 256, 128) + 7.0).astype(mx.bfloat16)
    entry = _kv(256, 126, keys=k0, values=v0)
    del k0, v0
    before_k = np.array(entry.keys[:, :, :126, :].astype(mx.float32))
    before_v = np.array(entry.values[:, :, :126, :].astype(mx.float32))

    assert draft_step.reserve_draft_history([entry], 129) is True
    assert entry.keys.shape == (1, 4, 4096, 128) and entry.values.shape == (1, 4, 4096, 128) and entry.offset == 126
    assert np.array_equal(np.array(entry.keys[:, :, :126, :].astype(mx.float32)), before_k)
    assert np.array_equal(np.array(entry.values[:, :, :126, :].astype(mx.float32)), before_v)
    assert draft_step.reserve_draft_history([entry], 4095) is False and entry.keys.shape[2] == 4096

    for need, expected_cap in ((4096, 8192), (8193, 12288), (12289, 16384), (16384, 20480), (20481, 24576)):
        assert draft_step.reserve_draft_history([entry], need) is True and entry.keys.shape[2] == expected_cap
    assert np.array_equal(np.array(entry.keys[:, :, :126, :].astype(mx.float32)), before_k)
    assert draft_step.reserve_draft_history([entry], 128) is False and entry.keys.shape[2] == 24576

    trimmed = _kv(125, 125)
    assert draft_step.reserve_draft_history([trimmed], 128) is True and trimmed.keys.shape[2] == 4096
    left_by_the_library = _kv(4351, 4200)
    assert draft_step.reserve_draft_history([left_by_the_library], 4202) is True and left_by_the_library.keys.shape[2] == 8192
    borrowed = _kv(256, 10)
    held_ref = borrowed.keys
    assert draft_step.reserve_draft_history([borrowed], 20) is False and borrowed.keys is held_ref

    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: False)
    low_mem = _kv(256, 10)
    assert draft_step.reserve_draft_history([low_mem], 20) is False and low_mem.keys.shape[2] == 256
    assert draft_step.reserve_draft_history([], 10) is False
    assert draft_step.reserve_draft_history([low_mem, trimmed], 10) is False


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_the_drafts_of_a_growing_chat_meet_the_sizes_of_its_checks_and_no_other(monkeypatch, depth):
    """A draft's program is recorded for the rows of its history and the rows it reads. Chats that cross every edge up to
    40,000 tokens, any part of each chain kept: they meet the check's size on either side, never one that only the crossing has."""

    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: True)
    chance, checks = random.Random(depth), {stepped_size(end, True) for end in range(2, 40_000) if end != 1024}
    for edge in (1024, *range(4096, 36_865, 4096)):
        for start in range(edge - 40, edge - 30):
            history, met = _kv(-(-start // 256) * 256, start, heads=1, dim=1), []
            while history.offset < edge + 30:
                draft_step.reserve_draft_history([history], history.offset + depth)
                rows = history.keys.shape[2]
                met.append((rows, draft_step._draft_extent(history.offset + depth, rows)))
                history.offset += chance.randint(1, depth + 1)
            assert len(set(met)) == 2 and set(met) <= checks, (start, set(met) - checks)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_dense_mrope_text_and_image_shift_share_binding_and_match_eager(tmp_path, dtype):
    model = tiny_model_with_draft_head(
        tmp_path, dense=True, hidden_size=256, head_dim=128, num_attention_heads=8, num_key_value_heads=1,
    )
    model.set_dtype(dtype)
    text = model.language_model
    mtp_attn = text.mtp.layers[0].self_attn
    mtp_attn.rope = DenseMRopeAdapter(mtp_attn.rope, axes=(11, 11, 10), role="mtp")

    linear = nn.Linear(256, 128, bias=False)
    linear.set_dtype(dtype)
    wrapper = _full_vocab_head(nn.QuantizedLinear.from_linear(linear, group_size=64, bits=4), mx.arange(0, 256, 2, dtype=mx.uint32), 256)
    text._mtplx_draft_lm_head = text._mtplx_frspec_draft_head = wrapper
    rt = MTPLXRuntime(model=model, tokenizer=None, model_path=tmp_path, mtp_enabled=True, contract=MTPContract())
    step = draft_step.Step(text, draft_step._geometry(text), ProofCache(None, None))
    rt._mtplx_exact_draft = step

    hidden = mx.random.normal((1, 1, 256), key=mx.random.key(11)).astype(dtype)
    token = mx.array([[5]], dtype=mx.int32)
    keys0 = mx.random.normal((1, 1, 256, 128), key=mx.random.key(12)).astype(dtype)
    vals0 = mx.random.normal((1, 1, 256, 128), key=mx.random.key(13)).astype(dtype)
    mx.eval(hidden, token, keys0, vals0)
    def _mk(off=126):
        return _kv(256, off, heads=1, dim=128, dtype=dtype, keys=keys0, values=vals0)

    bound_text = step.binding(rt, hidden, token, [_mk(126)], None, draft_step.CUT)
    assert bound_text is not None and bound_text[-1] == 126

    prompt_pos = np.broadcast_to(np.arange(126, dtype=np.int32), (3, 126)).copy()
    prompt_pos[:, 10] = (5, 12, 19)
    mrope_state = DenseMRopeState(prompt_pos, delta=-42)

    with dense_mrope_scope(mrope_state):
        c_img = _mk(126)
        bound_img = step.binding(rt, hidden, token, [c_img], None, draft_step.CUT)
        assert bound_img is not None and bound_img[-1] == 84
        assert bound_img[1] is bound_text[1] and bound_img[2] is bound_text[2] and bound_img[3:5] == bound_text[3:5]
        proj_i, origin_img = bound_img[2], bound_img[-1]

        # Live prefix extents avoid Accelerate CPU BLAS padded-SDPA FP16 1-ULP rounding; _draft_extent is tested above.
        eager_cache = _mk(126)
        eager_logits, eager_hidden = model.mtp_forward(
            hidden, token, mtp_cache=[eager_cache], return_hidden=True,
            mtp_hidden_variant=rt.contract.hidden_variant, concat_order=rt.contract.concat_order,
        )
        prog_out = draft_step.program(
            text, hidden, token, c_img.keys, c_img.values, mx.array(126, mx.int32), mx.array(origin_img, mx.int32),
            extent=127, order=rt.contract.concat_order, variant=rt.contract.hidden_variant, table=step.table, project=proj_i,
        )
        mx.eval(eager_logits, eager_hidden, eager_cache.keys, eager_cache.values, *prog_out)
        expanded = wrapper.expand_logits(prog_out[0], prog_out[4])
        mx.eval(expanded)
        assert_bit_equal(
            [expanded, prog_out[1], prog_out[2][:, :, :127, :], prog_out[3][:, :, :127, :]],
            [eager_logits, eager_hidden, eager_cache.keys[:, :, :127, :], eager_cache.values[:, :, :127, :]],
        )

        wrapper.arm_prescatter_capture(True)
        plan = sampling.SampledChainPlan(wrapper, np.asarray(wrapper._ids), wrapper._ids, 128, 256, 8, 1.0, 0.95)
        uniforms = [0.25, 0.55, 0.85]
        chain_cache = _mk(126)
        chain_out = proposal_chain._body(
            step, plan, proj_i, (127, 128, 129), rt.contract.concat_order, rt.contract.hidden_variant,
        )(
            hidden, token, chain_cache.keys, chain_cache.values, mx.array(126, mx.int32),
            mx.array(origin_img, mx.int32), mx.array(uniforms, mx.float32), plan.ids_mx,
        )
        mx.eval(*chain_out)
        ref_cache, ref_h, ref_t = _mk(126), hidden, token
        for j, u in enumerate(uniforms):
            rl, rh = model.mtp_forward(
                ref_h, ref_t, mtp_cache=[ref_cache], return_hidden=True,
                mtp_hidden_variant=rt.contract.hidden_variant, concat_order=rt.contract.concat_order,
            )
            sup = sampling.device_support(plan, rl)
            pred = sampling.device_predict(plan, *sup, mx.array(u, dtype=mx.float32)).reshape(1, 1).astype(mx.int32)
            mx.eval(*sup, pred, rh)
            assert_bit_equal(chain_out[j * 5 : (j + 1) * 5], [*sup, pred, rh])
            ref_h, ref_t = rh, pred
        assert_bit_equal(
            [chain_out[-2][:, :, :129, :], chain_out[-1][:, :, :129, :]],
            [ref_cache.keys[:, :, :129, :], ref_cache.values[:, :, :129, :]],
        )

        assert step.binding(rt, hidden, token, [_mk(9)], None, draft_step.CUT) is not None
        assert step.binding(rt, hidden, token, [_mk(10)], None, draft_step.CUT) is None
        assert launch_cuts.report()[draft_step.CUT]["declined"]["image row uses separate rotary axes"] >= 1
        assert mrope_state.plan(9, 1) == ("shift", 9) and mrope_state.plan(10, 1)[0] == "axes"

    assert step.binding(rt, hidden, token, [_mk(256)], None, draft_step.CUT) is None
    assert launch_cuts.report()[draft_step.CUT]["declined"]["draft history growth"] >= 1
    c_borrowed = _mk(100)
    held = c_borrowed.keys
    assert step.binding(rt, hidden, token, [c_borrowed], None, draft_step.CUT) is None and c_borrowed.keys is held
    assert launch_cuts.report()[draft_step.CUT]["declined"]["draft history arrays are borrowed"] >= 1


def test_generate_mtpk_sampled_chain_cold_start_then_native_and_warm_100pct(monkeypatch):
    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: True)
    monkeypatch.setenv(launch_cuts.ENV, "0")
    base_res = _run_generate(_make_runtime(site=None), max_tokens=36, seed=77)
    assert base_res.stats.draft_native_rounds == 0 and base_res.stats.draft_native_pct == 0.0
    assert base_res.stats.decline_counters.get("sampled_chain_eager", 0) == base_res.stats.draft_total_rounds

    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    site = _FakeDraftSite(schedule=["warming", "warming", "recording", "recording", "verifying"])
    observed_caps: list[int] = []
    monkeypatch.setattr(proposal_chain, "run", _proposal_chain_runner(site=site, observed_caps=observed_caps))

    res1 = _run_generate(_make_runtime(site=site, kv_cap=256, kv_offset=0), max_tokens=36, seed=77)
    assert list(res1.tokens) == list(base_res.tokens)
    assert observed_caps and all(cap == 4096 for cap in observed_caps)
    s1 = res1.stats
    if engine_runtime.available():
        assert s1.decline_counters.get("permanent_eager", 0) == s1.verify_total_rounds
    assert s1.draft_total_rounds > 5 and s1.draft_native_rounds == s1.draft_total_rounds - 5
    assert _draft_declines(s1) == {"native_site:warming": 2, "native_site:recording": 2, "native_site:verifying": 1}
    assert s1.v3_runtime_receipt["draft_site_lifecycle"] == {"warming": 2, "recording": 2, "verifying": 1}
    assert site.counters["native_calls"] == s1.draft_native_rounds

    observed_caps.clear()
    res2 = _run_generate(_make_runtime(site=site, kv_cap=125, kv_offset=120), max_tokens=30, seed=78)
    s2 = res2.stats
    assert observed_caps and all(cap == 4096 for cap in observed_caps)
    assert s2.draft_total_rounds > 0 and s2.draft_native_rounds == s2.draft_total_rounds
    assert s2.draft_native_pct == 100.0 and _draft_declines(s2) == {}
    assert "draft_site_lifecycle" not in s2.v3_runtime_receipt


def test_generate_mtpk_multi_round_cold_to_native_preserves_sole_kv_ownership(monkeypatch):
    """Cold-round eval in generate_mtpk must release mtp_cache K/V refs so round 2+
    passes reserve_draft_history growth (4096 -> 8192) and sole-owned proposal_chain."""
    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: True)
    site = _FakeDraftSite(schedule=["warming", "recording", "verifying"])
    observed_caps: list[int] = []
    monkeypatch.setattr(proposal_chain, "run", _proposal_chain_runner(site=site, observed_caps=observed_caps))

    before_pc = launch_cuts.report()[proposal_chain.CUT]["declined"].get("draft history arrays are borrowed", 0)
    before_ds = launch_cuts.report()[draft_step.CUT]["declined"].get("draft history arrays are borrowed", 0)
    res = _run_generate(_make_runtime(site=site, kv_cap=4096, kv_offset=4086), prompt_ids=[1, 2, 3], max_tokens=28, seed=77)
    s = res.stats
    assert observed_caps[0] == 4096 and 8192 in observed_caps
    assert launch_cuts.report()[proposal_chain.CUT]["declined"].get("draft history arrays are borrowed", 0) == before_pc
    assert launch_cuts.report()[draft_step.CUT]["declined"].get("draft history arrays are borrowed", 0) == before_ds
    assert s.draft_total_rounds > 3 and s.draft_native_rounds == s.draft_total_rounds - 3
    assert _draft_declines(s) == {"native_site:warming": 1, "native_site:recording": 1, "native_site:verifying": 1}


def test_generate_mtpk_surfaces_site_refusal_and_never_masks_partial_eager_steps(monkeypatch):
    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: True)
    site_ref = _FakeDraftSite(schedule=["refused:mismatch"] * 50)
    monkeypatch.setattr(proposal_chain, "run", _proposal_chain_runner(site=site_ref))
    res_ref = _run_generate(_make_runtime(site=site_ref), prompt_ids=[1, 2, 3], max_tokens=16, seed=12)
    assert res_ref.stats.draft_native_rounds == 0 and res_ref.stats.draft_native_pct == 0.0
    assert _draft_declines(res_ref.stats) == {"native_site:refused:mismatch": res_ref.stats.draft_total_rounds}

    site_partial = _FakeDraftSite(schedule=["warming"] * 50)
    monkeypatch.setattr(proposal_chain, "run", lambda *a, **kw: None)
    res_partial = _run_generate(_make_runtime(site=site_partial, partial_step_mod=3), prompt_ids=[1, 2, 3], max_tokens=16, seed=13)
    assert res_partial.stats.draft_native_rounds == 0
    assert res_partial.stats.decline_counters.get("exact_draft_step_non_native", 0) >= 1
    assert res_partial.stats.decline_counters.get("native_site:warming", 0) < res_partial.stats.draft_total_rounds


def test_generate_mtpk_mid_chain_cut_rolls_back_and_final_depth_tie_does_not_cut(monkeypatch):
    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: True)
    monkeypatch.setenv(launch_cuts.ENV, "0")
    ref = _run_generate(_make_runtime(site=None), prompt_ids=[2, 4, 6], max_tokens=20, seed=91)
    monkeypatch.delenv(launch_cuts.ENV, raising=False)

    site_cut = _FakeDraftSite()
    monkeypatch.setattr(proposal_chain, "run", _proposal_chain_runner(site=site_cut, corrupt_depth=0))
    res_cut = _run_generate(_make_runtime(site=site_cut), prompt_ids=[2, 4, 6], max_tokens=20, seed=91)
    assert list(res_cut.tokens) == list(ref.tokens)
    assert res_cut.stats.decline_counters.get("exact_proposal_chain_cut_serial_tail", 0) >= 5
    assert res_cut.stats.decline_counters.get("sampled_chain_eager", 0) == 0

    site_last = _FakeDraftSite()
    monkeypatch.setattr(proposal_chain, "run", _proposal_chain_runner(site=site_last, corrupt_depth=2))
    res_last = _run_generate(_make_runtime(site=site_last), prompt_ids=[2, 4, 6], max_tokens=20, seed=91)
    assert list(res_last.tokens) == list(ref.tokens)
    assert res_last.stats.draft_native_pct == 100.0 and _draft_declines(res_last.stats) == {}


def test_generate_mtpk_expected_value_policy_sampled_and_greedy(monkeypatch):
    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: True)
    site_ev = _FakeDraftSite()
    monkeypatch.setattr(proposal_chain, "run", _proposal_chain_runner(site=site_ev))
    res_ev = _run_generate(
        _make_runtime(site=site_ev), prompt_ids=[3, 5, 7], max_tokens=16, seed=44,
        adaptive_policy=_StubEVPolicy(stop_at=2),
    )
    assert res_ev.stats.draft_total_rounds > 0 and res_ev.stats.draft_native_pct == 100.0
    assert _draft_declines(res_ev.stats) == {}

    site_g = _FakeDraftSite(schedule=["warming", "warming", "warming"])
    seen_caps: list[int] = []
    res_g = _run_generate(
        _make_runtime(site=site_g, kv_cap=256, observed_step_caps=seen_caps),
        prompt_ids=[1, 2, 3, 4], max_tokens=20, temperature=0.0, top_p=1.0, top_k=0,
        adaptive_policy=_StubEVPolicy(stop_at=None), seed=5,
    )
    sg = res_g.stats
    assert seen_caps and all(cap == 4096 for cap in seen_caps)
    assert sg.draft_total_rounds > 1 and sg.draft_native_rounds == sg.draft_total_rounds - 1
    assert _draft_declines(sg) == {"native_site:warming": 1}
    assert sg.v3_runtime_receipt["draft_site_lifecycle"] == {"warming": 3}


@pytest.mark.parametrize("long_chat", [False, True])
def test_the_chain_drafts_every_round_the_last_single_word_and_a_long_chat_too(monkeypatch, long_chat):
    """One draft, and a history of 128 MiB (a chat past 28,672 tokens on the 27B, 9B and 4B), went step by step through Python."""

    monkeypatch.setattr(draft_step, "_room_for", lambda nbytes: True)
    if long_chat:
        monkeypatch.setattr(sampling, "INPLACE_WAIT_BYTES", 1)
    site, asked = _FakeDraftSite(), set()
    chain = _proposal_chain_runner(site=site)

    def run(rt, plan, hidden, token, cache, uniforms, *rest):
        asked.add(len(uniforms))
        return chain(rt, plan, hidden, token, cache, uniforms, *rest)

    monkeypatch.setattr(proposal_chain, "run", run)
    for limit in range(14, 22):  # some of them leave one word for the last round
        stats = _run_generate(_make_runtime(site=site), max_tokens=limit, seed=limit).stats
        assert stats.draft_native_rounds == stats.draft_total_rounds > 0 and _draft_declines(stats) == {}
    assert {1, 3} <= asked
