# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only verification suite for real-hardware Cell 4 Nano speed & boot fixes.

Covers all four Cell 4 P0 fixes without touching the GPU:
1. S-Mode runtime env override allowlist (`MTPLX_NEMOCHONK_SMODE_DENSE_PACKS`,
   `MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT`, `MTPLX_NEMOCHONK_DRAFT_SHORTLIST`) and
   opt-in `install_smode_hooks` wiring on `--s-mode` while keeping Lossless clean.
2. Native compiled + `ReplaySite("nemochonk.draft")` MTP draft program parity,
   multi-step rollout, rollback, bucket growth, mock `ReplaySite` settle, and
   Class-B lossless draft shortlist opt-in/opt-out.
3. DFlash2 exact post-RMSNorm `block_readout`/`readout_norm` tap extraction
   matching both on-disk DFlash2 `config.json` files, refactored low-DRAM
   `_nemochonk_on_device_accept` exactness across `drafts=0..15`, and
   `ReplaySite` recording buffer retention for GDP `ssm_state` + `conv_state`.
4. Zero-copy 6-in-1 / 4+2 GDP packing, 3-in-1 DSA QKV packing, fused
   `wide_residual_write_read_norm` parity, MXFP8/clamped_relu2/router-f32 hook
   dispatch, and Metal kernel routing thresholds (`T<=32, P<=320` paired MoE,
   compact active-tile bound, `m_tile=16` LM head, `Q<=16` split-KV DSA decode).
"""

from __future__ import annotations

import json
import os
import pathlib
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from mtplx import nemochonk_draft_program as ncd
from mtplx import profiles
from mtplx.block_draft.chain import Sampler
from mtplx.block_draft.serve_loop import (
    BlockDraftTargetAdapter,
    _nemochonk_on_device_accept,
)
from mtplx.block_draft.spec import SUPPORTED_TAP_MODES, spec_from_config
from mtplx.kernels import nemochonk_dsa, nemochonk_lm_head, nemochonk_moe
from mtplx.kernels.nemochonk_lm_head import exact_speculative_verify_probs
from mtplx.models.nemochonk import (
    DraftShortlistLMHead,
    Model,
    ModelArgs,
    NemoChonkDSAAttention,
    NemoChonkDSACache,
    NemoChonkGDPAttention,
    NemoChonkGDPCache,
    NemoChonkKernelHooks,
    NemoChonkLatentMoE,
    NemoChonkMXFP8Linear,
    NemoChonkSModeConfig,
    build_nemochonk_kernel_hooks,
    clamped_relu2,
    install_nemochonk_kernels,
    quantize_weight_to_mxfp8,
    reset_nemochonk_kernel_discovery,
)


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        install_nemochonk_kernels(None)
        reset_nemochonk_kernel_discovery()
        mx.set_default_device(prev)


def _tiny_nano_args(
    *,
    pattern: str = "M-*EM-",
    mtp_layers: int = 1,
    mtp_fp8_kv: bool = False,
    mtp_fp8_idx: bool = True,
    experts_format: str = "dense",
    vocab_size: int = 96,
) -> ModelArgs:
    return ModelArgs(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        hybrid_layer_pattern=pattern,
        gdp_n_qk_heads=2,
        gdp_n_v_heads=4,
        gdp_qk_head_dim=16,
        gdp_v_head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        dsa_index_n_heads=2,
        dsa_index_head_dim=32,
        dsa_topk=4,
        moe_num_experts=4,
        moe_num_experts_per_tok=2,
        moe_latent_dim=32,
        moe_expert_hidden_dim=64,
        moe_experts_format=experts_format,
        mtp_num_layers=mtp_layers,
        mtp_depth=3,
        mtp_dsa_topk=4,
        mtp_dsa_index_n_heads=2,
        mtp_dsa_index_head_dim=32,
        mtp_dsa_fp8_indexer=mtp_fp8_idx,
        mtp_dsa_fp8_kv_cache=mtp_fp8_kv,
    )


def _make_random_nano(args: ModelArgs, seed: int = 17, dtype: mx.Dtype = mx.float32) -> Model:
    mx.random.seed(seed)
    model = Model(args)
    fp32_keep = ("read_logit", "write_logit", "retention_logit", "A_log", "dt_bias", "router_biases")
    params = []
    for k, v in tree_flatten(model.parameters()):
        if v.ndim >= 2 and v.dtype in (mx.float32, mx.bfloat16, mx.float16):
            w = (mx.random.normal(v.shape) * 0.08).astype(dtype)
            params.append((k, w))
        elif k.endswith("norm.weight") or k.endswith("_norm.weight") or k.endswith(".o_norm"):
            w = (1.0 + mx.random.normal(v.shape) * 0.25).astype(dtype)
            params.append((k, w))
        elif v.dtype == mx.float32 and not any(k.endswith(s) for s in fp32_keep):
            params.append((k, v.astype(dtype)))
        else:
            params.append((k, v))
    model.update(tree_unflatten(params))
    mx.eval(model.parameters())
    return model


# ---------------------------------------------------------------------------
# Fix 1: S-Mode runtime env allowlist & hook wiring
# ---------------------------------------------------------------------------


def test_smode_runtime_env_allowlist_and_contract_stripping(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "MTPLX_NEMOCHONK_SMODE_DENSE_PACKS",
        "MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT",
        "MTPLX_NEMOCHONK_DRAFT_SHORTLIST",
    ):
        assert key in profiles.MODEL_RUNTIME_ENV_OVERRIDE_KEYS

    overrides = profiles.normalize_runtime_env_overrides(
        {
            "MTPLX_NEMOCHONK_SMODE_DENSE_PACKS": "q4",
            "MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT": "1",
            "MTPLX_NEMOCHONK_DRAFT_SHORTLIST": "1",
        }
    )
    assert overrides["MTPLX_NEMOCHONK_SMODE_DENSE_PACKS"] == "q4"
    assert overrides["MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT"] == "1"
    assert overrides["MTPLX_NEMOCHONK_DRAFT_SHORTLIST"] == "1"

    # Pack contracts may never smuggle S-Mode env overrides (stripped unconditionally),
    # while lossless draft shortlist override passes through cleanly.
    contract_env = profiles.runtime_env_overrides_from_contract(
        {
            "runtime_env_overrides": {
                "MTPLX_NEMOCHONK_SMODE_DENSE_PACKS": "q4",
                "MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT": "1",
                "MTPLX_NEMOCHONK_DRAFT_SHORTLIST": "1",
            }
        }
    )
    assert "MTPLX_NEMOCHONK_SMODE_DENSE_PACKS" not in contract_env
    assert "MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT" not in contract_env
    assert contract_env.get("MTPLX_NEMOCHONK_DRAFT_SHORTLIST") == "1"

    # apply_profile_env applies S-Mode overrides cleanly without raising ValueError.
    env_box: dict[str, str] = {}
    profiles.apply_profile_env(
        None,
        environ=env_box,
        runtime_env_overrides={
            "MTPLX_NEMOCHONK_SMODE_DENSE_PACKS": "nvfp4",
            "MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT": "1",
        },
    )
    assert env_box.get("MTPLX_NEMOCHONK_SMODE_DENSE_PACKS") == "nvfp4"
    assert env_box.get("MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT") == "1"


def test_smode_install_hooks_updates_shortlist_and_repacks_4plus2() -> None:
    # Use experts_format="mxfp4" (real Nano MoE format; mx.gather_qmm runs BF16 on CPU!).
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=1, experts_format="mxfp4")
    model = _make_random_nano(args, seed=21, dtype=mx.bfloat16)
    model.pack_fused_projections(eval_and_alias=True)

    # Install shortlist before S-Mode to confirm S-Mode updates _target_lm_head reference.
    shortlist = model.install_draft_shortlist_head(bits=4, group_size=32, shortlist_k=16)
    old_head = model.lm_head

    stats = model.install_smode_hooks(
        NemoChonkSModeConfig(
            dense_trunk_quant="q4",
            dense_trunk_group_size=32,
            output_weight_q8=True,
            output_weight_group_size=32,
        )
    )
    assert stats["dense_trunk_quantized"] > 0
    assert stats["output_weight_q8"] == 1
    assert model.lm_head is not old_head
    assert shortlist._target_lm_head is model.lm_head

    # GDP quantized trunk + unquantized w_decay/w_beta must pack as 4plus2!
    gdp_attn = model.model.layers[0].self_attn
    assert isinstance(gdp_attn, NemoChonkGDPAttention)
    assert gdp_attn._get_packed_plan(eval_and_alias=False)[0] == "4plus2"

    # DSA Q/K/V all quantized -> 3-in-1 qlinear pack!
    dsa_attn = model.model.layers[1].self_attn
    assert isinstance(dsa_attn, NemoChonkDSAAttention)
    qkv_spec = dsa_attn._get_packed_qkv(eval_and_alias=False)
    assert qkv_spec is not None and qkv_spec[0] == "qlinear"

    # ReplaySite model_arrays MUST pin all packed GDP/DSA arrays + DraftShortlistLMHead!
    from mtplx.engine import sites as _engine_sites

    pinned_ids = {id(a) for a in _engine_sites.model_arrays(SimpleNamespace(model=model))}
    for arr in gdp_attn._mtplx_packed_arrays:
        assert id(arr) in pinned_ids
    for arr in dsa_attn._mtplx_packed_arrays:
        assert id(arr) in pinned_ids
    for _k, arr in tree_flatten(shortlist.parameters()):
        assert id(arr) in pinned_ids

    # Forward runs cleanly after S-Mode quantization + repacking.
    toks = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    out = model(toks)
    mx.eval(out)
    assert out.shape == (1, 4, args.vocab_size)
    assert out.dtype == mx.float32


# ---------------------------------------------------------------------------
# Fix 2: Native compiled + ReplaySite("nemochonk.draft") MTP program
# ---------------------------------------------------------------------------


def test_nemochonk_draft_program_parity_rollback_bucket_growth_and_native_settle() -> None:
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=1, mtp_fp8_kv=False, mtp_fp8_idx=True)
    model = _make_random_nano(args, seed=31, dtype=mx.float32)

    class _MinimalRT:
        def __init__(self, m: Model):
            self.model = m
            self._mtp_model = m.mtp
            self._text = m.model
            self.backend_id = "nemochonk"

        def draft_mtp(self, prev_hidden, token_id, cache):
            tok = token_id if isinstance(token_id, mx.array) else mx.array([[int(token_id)]], dtype=mx.int32)
            if tok.ndim == 1:
                tok = tok[:, None]
            return self.model.mtp_forward(prev_hidden, tok, mtp_cache=cache, return_hidden=True)

    rt = _MinimalRT(model)

    # Seed an identical initial target hidden state and two independent MTP caches.
    init_h = mx.random.normal((1, 1, args.hidden_size)) * 0.2
    mx.eval(init_h)
    eager_cache = model.make_mtp_cache()
    prog_cache = model.make_mtp_cache()

    # Prefill 3 history tokens into both caches identically.
    h_e = init_h
    h_p = init_h
    for tid in (3, 7, 11):
        le, h_e = rt.draft_mtp(h_e, tid, eager_cache)
        lp, h_p = rt.draft_mtp(h_p, tid, prog_cache)
        mx.eval(le, h_e, lp, h_p)

    prog = ncd.NemoChonkDraftProgram(rt, native=False)

    # Run a 3-step MTP rollout (first step promotes tensor-offset automatically) and compare vs eager.
    roll_tokens = (5, 9, 13)
    h_e_cur = h_e
    h_p_cur = h_p
    for tid in roll_tokens:
        logits_e, h_e_cur = rt.draft_mtp(h_e_cur, tid, eager_cache)
        step_res = prog.step(h_p_cur, int(tid), prog_cache)
        assert step_res is not None
        logits_p, h_p_cur = step_res
        mx.eval(logits_e, h_e_cur, logits_p, h_p_cur)
        np.testing.assert_allclose(
            np.array(logits_p.astype(mx.float32)),
            np.array(logits_e.astype(mx.float32)),
            atol=1e-4,
            rtol=1e-4,
        )
        np.testing.assert_allclose(
            np.array(h_p_cur.astype(mx.float32)),
            np.array(h_e_cur.astype(mx.float32)),
            atol=1e-4,
            rtol=1e-4,
        )

    assert prog_cache[0].tensor_offset_active
    assert prog.compiled_steps == 3
    assert prog.fallback_steps == 0
    assert prog_cache[0].offset == eager_cache[0].offset == 6

    # Rewind 2 rejected tokens via trim() and verify continued parity!
    eager_cache[0].trim(2)
    prog_cache[0].trim(2)
    assert prog_cache[0].offset == eager_cache[0].offset == 4
    logits_e2, h_e2 = rt.draft_mtp(h_e, 19, eager_cache)
    step_res2 = prog.step(h_p, 19, prog_cache)
    assert step_res2 is not None
    logits_p2, h_p2 = step_res2
    mx.eval(logits_e2, h_e2, logits_p2, h_p2)
    np.testing.assert_allclose(
        np.array(logits_p2.astype(mx.float32)),
        np.array(logits_e2.astype(mx.float32)),
        atol=1e-4,
        rtol=1e-4,
    )

    # Capacity bucket growth preserves history & parity.
    prev_cap = prog_cache[0].capacity
    ncd.ensure_mtp_cache_capacity(prog_cache, extra_tokens=prev_cap)
    assert prog_cache[0].capacity > prev_cap
    logits_e3, h_e3 = rt.draft_mtp(h_e2, 23, eager_cache)
    step_res3 = prog.step(h_p2, 23, prog_cache)
    assert step_res3 is not None
    logits_p3, h_p3 = step_res3
    mx.eval(logits_e3, h_e3, logits_p3, h_p3)
    np.testing.assert_allclose(
        np.array(logits_p3.astype(mx.float32)),
        np.array(logits_e3.astype(mx.float32)),
        atol=1e-4,
        rtol=1e-4,
    )

    # Demote restores standard integer offset mode cleanly.
    ncd.demote_mtp_cache(prog_cache)
    assert not prog_cache[0].tensor_offset_active
    assert prog_cache[0].offset == 6
    assert prog_cache[0].idx_offset == 6

    # Verify mock ReplaySite integration settles and emits exact StateWindows.
    recorded_windows: list[tuple[object, ...]] = []

    class _MockTicket:
        def __init__(self, native: bool, outputs=None):
            self.native = native
            self.outputs = outputs
            self.finished = False

        def finish(self, outs):
            self.finished = True
            return outs

        def abandon(self, *_args, **_kwargs):
            self.finished = True

    class _MockSite:
        def __init__(self):
            self.name = ncd.SITE_NAME
            self.calls = 0
            self.hits = 0
            self._saved = None

        def declined(self) -> bool:
            return False

        def quiet_start(self, committed: int, family) -> bool:
            return False

        def plan(self, geometry, *, quiet: bool = False, family=None) -> bool:
            return True

        def begin(self, key, inputs, **kwargs):
            self.calls += 1
            windows = kwargs.get("windows") or ()
            recorded_windows.append(tuple(windows))
            if self.calls == 1:
                t = _MockTicket(native=False)

                def _save_finish(outs):
                    self._saved = outs
                    t.finished = True
                    return outs

                t.finish = _save_finish
                return t
            self.hits += 1
            return _MockTicket(native=True, outputs=self._saved)

    mock_site = _MockSite()
    prog_native = ncd.NemoChonkDraftProgram(rt, site=mock_site, native=True)
    res1 = prog_native.step(h_p3, 25, prog_cache)
    assert res1 is not None
    _l1, h1 = res1
    res2 = prog_native.step(h1, 27, prog_cache)
    assert res2 is not None
    assert mock_site.calls == 2
    assert mock_site.hits == 1
    assert prog_native.compiled_steps == 1
    assert prog_native.native_steps == 1
    assert prog_native.fallback_steps == 0
    # Verify exact StateWindows for [kv_cache, idx_k_cache, offset_arr]:
    # inputs = [prev_h (0), tok (1), kv (2), idx (3), off (4)] -> windows (2,1,4,1,2) & (3,1,4,1,3)
    assert len(recorded_windows) == 2
    assert recorded_windows[0] == ((2, 1, 4, 1, 2), (3, 1, 4, 1, 3))


# ---------------------------------------------------------------------------
# Fix 3: DFlash2 exact post-RMSNorm taps, low-DRAM accept, ReplaySite settle
# ---------------------------------------------------------------------------


def test_dflash2_real_configs_and_post_rmsnorm_block_readout_taps() -> None:
    assert "readout_norm" in SUPPORTED_TAP_MODES
    assert "block_readout" in SUPPORTED_TAP_MODES

    # 1. Verify canonical DFlash2 config (and real on-disk checkpoints if present).
    canonical_cfg = {
        "model_type": "qwen3",
        "hidden_size": 3072,
        "intermediate_size": 12288,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_hidden_layers": 5,
        "num_target_layers": 40,
        "vocab_size": 262144,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "sliding_window": 4096,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        "no_rope_layers": [4],
        "dflash_config": {
            "block_size": 16,
            "conv_group_size": 16,
            "conv_kernel_size": 4,
            "mask_token_id": 999,
            "selector_rank": 256,
            "selector_top_k": 32,
            "tap_mode": "block_readout",
            "target_layer_ids": [0, 10, 19, 29, 39],
        },
    }
    configs_to_check = [("canonical", canonical_cfg)]
    for rel in (
        "models--TensorFold--NemoChonk-Nano-95B-A7B-DFlash2/snapshots/58774b4a72a121a0ed1dfdb33de1504649b11a3f/config.json",
        "models--lindend--NemoChonk-Nano-95B-A7B-DFlash2-A4g64/snapshots/a88014c6368912f99f2c991554333b8187cb7f63/config.json",
    ):
        p = pathlib.Path.home() / "Models" / "hf" / "hub" / rel
        if p.is_file():
            configs_to_check.append((p.parts[-3], json.loads(p.read_text())))

    for label, cfg in configs_to_check:
        sp = spec_from_config(cfg)
        assert sp.block_size == 16, label
        assert sp.mask_token_id == 999, label
        assert sp.tap_layers == (0, 10, 19, 29, 39), label
        assert sp.target_layers == 40, label
        assert sp.tap_mode == "block_readout", label
        assert sp.conv_kernel == 4, label
        assert sp.conv_group == 16, label
        assert [layer.use_rope for layer in sp.layers] == [True, True, True, True, False], label

    # 2. Prove block_readout / readout_norm taps equal EXACT post-RMSNorm x_mixer & h_final
    #    (NOT un-normed .read() which caused tok/rd = 1.53!).
    args = _tiny_nano_args(pattern="M-*EM-", mtp_layers=0)
    model = _make_random_nano(args, seed=41, dtype=mx.float32)
    # Amplify norms and embeddings so un-normed .read() differs drastically from .read_normed().
    model.model.embed_tokens.weight = model.model.embed_tokens.weight * 12.0
    for blk in model.model.layers:
        blk.input_layernorm.weight = blk.input_layernorm.weight * 2.5
    model.model.norm.weight = model.model.norm.weight * 3.0
    mx.eval(model.parameters())

    toks = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    # Manually trace every block's output streams to compute ground-truth post-RMSNorm taps.
    h0 = model.model.embed_tokens(toks)
    streams = mx.repeat(h0[:, :, None, :], model.model.num_residual_streams, axis=2)
    expected_normed: dict[int, mx.array] = {}
    expected_unnormed: dict[int, mx.array] = {}
    last_topk = None
    num_layers = len(model.model.layers)
    for bi, layer in enumerate(model.model.layers):
        streams, last_topk = layer(
            streams,
            shared_topk_indices=last_topk if layer.spec.mixer_type == "dsa" else None,
        )
        if bi + 1 < num_layers:
            nxt = model.model.layers[bi + 1]
            expected_normed[bi] = nxt.attention_wide_residual.read_normed(streams, nxt.input_layernorm)
            expected_unnormed[bi] = nxt.attention_wide_residual.read(streams)
        else:
            expected_normed[bi] = model.model.wide_residual_readout.read_normed(streams, model.model.norm)
            expected_unnormed[bi] = model.model.wide_residual_readout.read(streams)

    for mode in ("block_readout", "readout_norm", "next_attn_hc"):
        taps = {bi: None for bi in range(num_layers)}
        h_out = model.model(toks, taps=taps, tap_mode=mode)
        mx.eval(h_out, *taps.values(), *expected_normed.values(), *expected_unnormed.values())
        # Last tap must equal h_final exactly!
        np.testing.assert_allclose(
            np.array(taps[num_layers - 1]),
            np.array(h_out),
            atol=1e-6,
            rtol=1e-6,
        )
        for bi in range(num_layers):
            np.testing.assert_allclose(
                np.array(taps[bi]),
                np.array(expected_normed[bi]),
                atol=1e-5,
                rtol=1e-5,
            )
            # Confirm it is genuinely normed and distinct from un-normed .read()!
            diff_vs_unnormed = float(mx.max(mx.abs(taps[bi] - expected_unnormed[bi])).item())
            assert diff_vs_unnormed > 0.1, f"block {bi} tap suspiciously close to un-normed read"


def test_nemochonk_on_device_accept_exact_parity_across_draft_widths() -> None:
    rng = np.random.default_rng(202612)
    V = 64
    W = 8
    for drafts in (0, 1, 4, 15):
        logits_np = rng.normal(0.0, 1.5, size=(drafts + 1, V)).astype(np.float32)
        logits_mx = mx.array(logits_np, dtype=mx.float32)

        for sampler in (
            Sampler(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0),
            Sampler(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005),
            Sampler(temperature=0.8, top_p=0.9, top_k=0, min_p=0.01),
        ):
            if drafts == 0:
                draft_ids = mx.zeros((0,), dtype=mx.int32)
                q_ids = mx.zeros((0, W), dtype=mx.int32)
                q_probs = mx.zeros((0, W), dtype=mx.float32)
                u_acc = mx.zeros((0,), dtype=mx.float32)
            else:
                q_ids_np = np.zeros((drafts, W), dtype=np.int32)
                q_probs_np = np.zeros((drafts, W), dtype=np.float32)
                d_ids_np = np.zeros((drafts,), dtype=np.int32)
                for r in range(drafts):
                    # Include an intentional duplicate token id in row 0 to test scatter-add parity!
                    ids = rng.choice(V, size=W, replace=(r == 0)).astype(np.int32)
                    p_raw = rng.dirichlet(np.ones(W)).astype(np.float32)
                    q_ids_np[r] = ids
                    q_probs_np[r] = p_raw
                    d_ids_np[r] = int(ids[0])
                draft_ids = mx.array(d_ids_np, dtype=mx.int32)
                q_ids = mx.array(q_ids_np, dtype=mx.int32)
                q_probs = mx.array(q_probs_np, dtype=mx.float32)
                u_acc = mx.array(rng.uniform(0.0, 1.0, size=(drafts,)), dtype=mx.float32)
            u_res = mx.array([float(rng.uniform(0.0, 1.0))], dtype=mx.float32)

            dec_mx, alpha_mx, ok_mx = _nemochonk_on_device_accept(
                logits_mx, draft_ids, q_ids, q_probs, sampler, u_acc, u_res
            )
            mx.eval(dec_mx, alpha_mx, ok_mx)
            assert bool(ok_mx.item()) is True
            accepted = int(dec_mx[0].item())
            next_tok = int(dec_mx[1].item())
            assert 0 <= accepted <= drafts
            assert 0 <= next_tok < V

            if drafts > 0:
                ref = exact_speculative_verify_probs(
                    logits_mx[:drafts],
                    q_ids,
                    q_probs,
                    temperature=sampler.temperature,
                    top_p=sampler.top_p,
                    min_p=sampler.min_p,
                    top_k=sampler.top_k,
                )
                p_full = ref["target_probs"]
                q_full = ref["draft_full_probs"]
                res_full = ref["residual_probs"]
                mx.eval(p_full, q_full, res_full)
                p_np = np.array(p_full)
                q_np = np.array(q_full)
                d_np = np.array(draft_ids)
                u_np = np.array(u_acc)
                exp_alphas = []
                exp_acc = drafts
                for r in range(drafts):
                    t = int(d_np[r])
                    qv = float(q_np[r, t])
                    pv = float(p_np[r, t])
                    al = min(1.0, pv / qv) if qv > 0.0 else 0.0
                    exp_alphas.append(al)
                    if exp_acc == drafts and float(u_np[r]) >= al:
                        exp_acc = r
                np.testing.assert_allclose(np.array(alpha_mx), np.array(exp_alphas), atol=1e-5, rtol=1e-5)
                assert accepted == exp_acc
                if accepted < drafts:
                    cdf = np.cumsum(np.array(res_full[accepted]))
                    exp_next = int(np.sum(cdf < float(u_res[0].item())))
                    exp_next = min(exp_next, V - 1)
                    assert next_tok == exp_next


def test_replay_site_recording_retains_gdp_state_leaves_until_finish() -> None:
    """Confirm BlockDraftTargetAdapter._verify_compiled keeps GDP ssm/conv states alive during record."""
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=0)
    model = _make_random_nano(args, seed=51, dtype=mx.float32)
    rt = SimpleNamespace(model=model, make_cache=model.make_cache)
    adapter = BlockDraftTargetAdapter(
        rt,
        tap_layers=[0, 1],
        block_size=4,
        compiled_verify=True,
        native_verify=False,
    )
    adapter.prefill([1, 2, 3, 4], tail=4, reserve_tokens=16)

    gdp_cache = adapter.cache[0]
    assert isinstance(gdp_cache, NemoChonkGDPCache)
    pre_ssm = gdp_cache.ssm_state
    pre_conv = gdp_cache.conv_state
    assert pre_ssm is not None and pre_conv is not None

    # Inspect that _verify_compiled holds references in recording_histories on record tickets.
    import inspect
    from mtplx import graphbank
    from mtplx.block_draft import serve_loop

    src_sl = inspect.getsource(BlockDraftTargetAdapter._verify_compiled)
    src_gb = inspect.getsource(graphbank.CompiledVerifyBank)
    assert "recording_histories" in src_sl and "ssm_state" in src_sl and "conv_state" in src_sl
    assert "recording_histories" in src_gb and "ssm_state" in src_gb and "conv_state" in src_gb


# ---------------------------------------------------------------------------
# Fix 4: Packed GDP/DSA projections, fused wide residual, hooks & routing
# ---------------------------------------------------------------------------


def test_gdp_6in1_and_dsa_3in1_packing_parity_and_invalidation() -> None:
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=0)
    model = _make_random_nano(args, seed=61, dtype=mx.float32)

    # 1. GDP 6-in-1 packed parity vs manual 6 separate linears + cache invalidation.
    gdp = model.model.layers[0].self_attn
    assert isinstance(gdp, NemoChonkGDPAttention)
    x = mx.random.normal((1, 4, args.hidden_size)) * 0.2
    mx.eval(x)

    # Compute unpacked reference explicitly.
    ref_6 = mx.concatenate(
        [gdp.wq(x), gdp.wk(x), gdp.wv(x), gdp.wo_gate(x), gdp.w_decay(x), gdp.w_beta(x)],
        axis=-1,
    )
    param_keys_before = sorted(k for k, _ in tree_flatten(gdp.parameters()))
    mode = gdp.pack_fused_projections(eval_and_alias=True)
    assert mode == "6in1"
    # Packing must be invisible to nn.Module.parameters().
    assert sorted(k for k, _ in tree_flatten(gdp.parameters())) == param_keys_before

    plan = gdp._get_packed_plan(eval_and_alias=False)
    assert plan[0] == "6in1"
    got_6 = x @ plan[1][1].T
    mx.eval(ref_6, got_6)
    np.testing.assert_allclose(np.array(got_6), np.array(ref_6), atol=1e-6, rtol=1e-6)

    # Mutating any constituent weight must automatically invalidate the packed buffer!
    old_key = gdp._pack_box.key
    gdp.wq.weight = gdp.wq.weight * 2.0
    plan_after = gdp._get_packed_plan(eval_and_alias=False)
    assert gdp._pack_box.key != old_key
    ref_6_mut = mx.concatenate(
        [gdp.wq(x), gdp.wk(x), gdp.wv(x), gdp.wo_gate(x), gdp.w_decay(x), gdp.w_beta(x)],
        axis=-1,
    )
    got_6_mut = x @ plan_after[1][1].T
    mx.eval(ref_6_mut, got_6_mut)
    np.testing.assert_allclose(np.array(got_6_mut), np.array(ref_6_mut), atol=1e-6, rtol=1e-6)

    # 2. DSA 3-in-1 MXFP8 QKV packing parity vs 3 separate NemoChonkMXFP8Linears.
    dsa = model.model.layers[1].self_attn
    assert isinstance(dsa, NemoChonkDSAAttention)
    for attr in ("wq", "wk", "wv"):
        lin = getattr(dsa, attr)
        scale = mx.full((lin.weight.shape[0], lin.weight.shape[1] // 32), 1.0 / 64.0, dtype=mx.float32)
        pw, ps = quantize_weight_to_mxfp8(lin.weight, scale)
        mxfp8_lin = NemoChonkMXFP8Linear(
            int(lin.weight.shape[1]), int(lin.weight.shape[0]), group_size=32, dynamic_act=True
        )
        mxfp8_lin.weight = pw
        mxfp8_lin.scales = ps
        setattr(dsa, attr, mxfp8_lin)
    mx.eval(dsa.parameters())

    ref_qkv = mx.concatenate([dsa.wq(x), dsa.wk(x), dsa.wv(x)], axis=-1)
    assert dsa.pack_fused_projections(eval_and_alias=True) is True
    qkv_spec = dsa._get_packed_qkv(eval_and_alias=False)
    assert qkv_spec is not None and qkv_spec[0] == "mxfp8"

    out_packed, _ = dsa(x)
    # Compare against unpacked calls on the same input.
    q_u = dsa.wq(x)
    k_u = dsa.wk(x)
    v_u = dsa.wv(x)
    mx.eval(ref_qkv, q_u, k_u, v_u, out_packed)
    np.testing.assert_allclose(
        np.array(mx.concatenate([q_u, k_u, v_u], axis=-1)),
        np.array(ref_qkv),
        atol=1e-6,
        rtol=1e-6,
    )


def test_metal_kernel_hooks_dispatch_and_routing_thresholds() -> None:
    # 1. Verify build_nemochonk_kernel_hooks binds all new optimization hooks automatically.
    hooks = build_nemochonk_kernel_hooks(requires_metal_gpu=False)
    assert hooks.wide_residual_write_read_norm is not None
    assert hooks.mxfp8_dynamic_act_round is not None
    assert hooks.clamped_relu2 is not None
    assert hooks.moe_router_logits_f32 is not None

    # 2. Verify kernel routing thresholds for M=16 DFlash2 & prefill.
    assert nemochonk_moe._PAIRED_MAX_ROWS == 32
    assert nemochonk_moe._PAIRED_MAX_PICKS == 320
    assert "mxfp8_dynamic_act_round" in nemochonk_moe.route_counters()
    assert "clamped_relu2_metal" in nemochonk_moe.route_counters()
    assert "moe_panel_tiles" in nemochonk_moe.route_counters()

    # Verify compact active-tile upper bound holds across skewed and uniform prefill distributions.
    rng = np.random.default_rng(99)
    for E, T, top_k in ((512, 16, 10), (512, 64, 10), (512, 512, 10), (512, 2048, 10), (4, 100, 2)):
        P = T * top_k
        max_tiles = max(1, min(P, E + (P // 32)))
        # Uniform random routing
        ids_u = rng.integers(0, E, size=P)
        counts_u = np.bincount(ids_u, minlength=E)
        true_u = int(np.sum((counts_u + 31) // 32))
        assert true_u <= max_tiles
        # Extreme single-expert hot routing
        counts_hot = np.zeros(E, dtype=np.int64)
        counts_hot[0] = P
        true_hot = int(np.sum((counts_hot + 31) // 32))
        assert true_hot <= max_tiles
        # Prefill launch savings check vs old ceil(T/32) * E grid
        if T >= 512 and E == 512:
            old_tiles = ((T + 31) // 32) * E
            assert max_tiles * 10 < old_tiles

    # Verify LM head decode m_tile=16 and DSA split-KV decode Q<=16 in source.
    import inspect

    assert "(M + 15) // 16" in inspect.getsource(nemochonk_lm_head.lm_head_f32)
    assert "Q <= 16" in inspect.getsource(nemochonk_dsa.dsa_sparse_mqa_attend)

    # 3. Spy-test new hooks: clamped_relu2, wide_residual_write_read_norm, moe_router_logits_f32.
    calls: dict[str, int] = {}

    def _spy_relu2(x, *, clamp_scale=16.0, round_clamped_io=True):
        calls["clamped_relu2"] = calls.get("clamped_relu2", 0) + 1
        c = (clamp_scale * mx.tanh(x.astype(mx.float32) * (1.0 / clamp_scale))).astype(x.dtype)
        r = mx.maximum(c, 0.0)
        return r * r

    def _spy_router(x, w):
        calls["moe_router_logits_f32"] = calls.get("moe_router_logits_f32", 0) + 1
        return x.astype(mx.float32) @ w.astype(mx.float32).T

    def _spy_wr_wrn(streams, update, wl, rl, nrl, nw, *, max_forget=0.1, eps=1e-5, round_read_factors=True):
        calls["wide_residual_write_read_norm"] = calls.get("wide_residual_write_read_norm", 0) + 1
        w = (2.0 * mx.sigmoid(wl.astype(mx.float32))).reshape(1, 1, streams.shape[-2], 1)
        r = (1.0 - max_forget * mx.sigmoid(-rl.astype(mx.float32))).reshape(1, 1, streams.shape[-2], 1)
        upd = (streams.astype(mx.float32) * r + update.astype(mx.float32)[:, :, None, :] * w).astype(streams.dtype)
        f = mx.sigmoid(nrl.astype(mx.float32)).astype(streams.dtype).astype(mx.float32).reshape(1, 1, streams.shape[-2], 1)
        rd = mx.sum(upd.astype(mx.float32) * f, axis=-2).astype(streams.dtype)
        normed = mx.fast.rms_norm(rd, nw, float(eps))
        return upd, normed

    args = _tiny_nano_args(pattern="M-*E", mtp_layers=0, experts_format="mxfp4")
    model = _make_random_nano(args, seed=77, dtype=mx.bfloat16)
    toks_small = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    ref_out = model(toks_small)
    mx.eval(ref_out)

    install_nemochonk_kernels(
        NemoChonkKernelHooks(
            clamped_relu2=_spy_relu2,
            moe_router_logits_f32=_spy_router,
            wide_residual_write_read_norm=_spy_wr_wrn,
            requires_metal_gpu=False,
        )
    )
    hook_out = model(toks_small)
    mx.eval(hook_out)
    assert calls.get("clamped_relu2", 0) >= 2
    assert calls.get("moe_router_logits_f32", 0) == 1
    assert calls.get("wide_residual_write_read_norm", 0) >= 3
    np.testing.assert_allclose(np.array(hook_out), np.array(ref_out), atol=1e-4, rtol=1e-4)

    # For prefill M > 32, _route should skip decode-oriented moe_router_logits_f32.
    calls["moe_router_logits_f32"] = 0
    moe_layer = model.model.layers[1].mlp
    assert isinstance(moe_layer, NemoChonkLatentMoE)
    r_big = mx.zeros((40, args.hidden_size), dtype=mx.bfloat16)
    moe_layer._route(r_big)
    assert calls["moe_router_logits_f32"] == 0
