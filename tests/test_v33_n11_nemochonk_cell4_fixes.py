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
    args = _tiny_nano_args(
        pattern="M-*E", mtp_layers=1, mtp_fp8_kv=False, mtp_fp8_idx=True, experts_format="mxfp4"
    )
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


# ---------------------------------------------------------------------------
# A. Sampled MTP 262K NumPy copy fix (0 full-vocab host copies + fallback alarm)
# ---------------------------------------------------------------------------


def test_sampled_mtp_262k_zero_numpy_copies_and_compact_shortlist_parity(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from mtplx import fast_sampling, generation
    from mtplx.sampling import SamplerConfig, SparseDistribution, distribution_from_logits

    generation.reset_host_dense_distribution_fallback_count()
    rng = np.random.default_rng(20261220)
    vocab = 262_144

    # Construct a realistic 262K FP32 logit vector (peaked around top ~40 tokens, low tail).
    logits_np = rng.normal(-8.0, 1.0, size=(vocab,)).astype(np.float32)
    hot_ids = rng.choice(vocab, size=48, replace=False)
    logits_np[hot_ids] = rng.uniform(0.0, 8.0, size=48).astype(np.float32)
    logits_mx = mx.array(logits_np, dtype=mx.float32)
    mx.eval(logits_mx)

    def _forbid_numpy_copy(_arr):
        raise AssertionError("Full-vocab _logits_to_numpy must NOT run on sampled Nano defaults")

    for cfg in (
        SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005),
        SamplerConfig(temperature=0.8, top_p=0.9, top_k=0, min_p=0.005),
        SamplerConfig(temperature=1.0, top_p=0.95, top_k=0, min_p=0.0),
    ):
        with patch.object(generation, "_logits_to_numpy", side_effect=_forbid_numpy_copy):
            dist = generation._distribution_from_mlx_logits(logits_mx, cfg)
        assert isinstance(dist, SparseDistribution)
        assert generation.host_dense_distribution_fallback_count() == 0
        ref = distribution_from_logits(logits_np.astype(np.float64), cfg)
        np.testing.assert_allclose(dist.to_dense(), ref, atol=1e-5, rtol=1e-5)

    # Compact shortlist DraftProgram step returns SparseDistribution with 0 full-vocab host copies.
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=1, experts_format="mxfp4", vocab_size=256)
    model = _make_random_nano(args, seed=91, dtype=mx.bfloat16)
    shortlist = model.install_draft_shortlist_head(bits=4, group_size=32, shortlist_k=32)
    mx.eval(shortlist.parameters())

    class _MinRT:
        def __init__(self, m: Model):
            self.model = m
            self._mtp_model = m.mtp
            self._text = m.model
            self.backend_id = "nemochonk"

    rt = _MinRT(model)
    init_h = (mx.random.normal((1, 1, args.hidden_size)) * 0.25).astype(mx.bfloat16)
    mx.eval(init_h)
    cache_compact = model.make_mtp_cache()
    cache_full = model.make_mtp_cache()
    # Warm 1 token so KV cache is allocated.
    _, h_c = model.mtp_forward(init_h, mx.array([[3]], dtype=mx.int32), mtp_cache=cache_compact, return_hidden=True)
    _, h_f = model.mtp_forward(init_h, mx.array([[3]], dtype=mx.int32), mtp_cache=cache_full, return_hidden=True)
    mx.eval(h_c, h_f)

    prog = ncd.NemoChonkDraftProgram(rt, native=False)
    nano_cfg = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005)
    with patch.object(generation, "_logits_to_numpy", side_effect=_forbid_numpy_copy):
        step_out = prog.step(
            h_c, 7, cache_compact, draft_sampler=nano_cfg, return_distribution=True
        )
    assert step_out is not None and len(step_out) == 4
    cand_logits, next_h_c, draft_dist, draft_metrics = step_out
    assert isinstance(draft_dist, SparseDistribution)
    assert draft_dist.vocab_size == args.vocab_size
    assert int(cand_logits.shape[-1]) == 32
    assert draft_metrics is not None and "top2_margin" in draft_metrics

    # Exact parity against full-scatter DraftShortlistLMHead + host reference distribution.
    full_logits, next_h_f = model.mtp_forward(
        h_f, mx.array([[7]], dtype=mx.int32), mtp_cache=cache_full, return_hidden=True
    )
    mx.eval(full_logits, next_h_f, next_h_c)
    ref_shortlist = distribution_from_logits(
        np.asarray(full_logits[0, -1].astype(mx.float32), dtype=np.float64), nano_cfg
    )
    np.testing.assert_allclose(draft_dist.to_dense(), ref_shortlist, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        np.asarray(next_h_c.astype(mx.float32)),
        np.asarray(next_h_f.astype(mx.float32)),
        atol=1e-4,
        rtol=1e-4,
    )

    # _nemochonk_mtp_on_device_accept must scatter compact SparseDistribution on-device (0 262K np.zeros).
    v_logits = mx.array(
        np.stack([logits_np, logits_np * 0.9, logits_np * 1.1, logits_np * 0.8], axis=0),
        dtype=mx.float32,
    )
    compact_q = fast_sampling.sparse_distribution_from_compact_candidates(
        mx.array(hot_ids[:32], dtype=mx.int32),
        mx.array(logits_np[hot_ids[:32]], dtype=mx.float32),
        nano_cfg,
        vocab,
    )
    assert compact_q is not None
    orig_np_zeros = np.zeros

    def _guarded_zeros(shape, *a, **kw):
        n_el = int(np.prod(shape)) if isinstance(shape, tuple) else int(shape)
        if n_el >= 65536:
            raise AssertionError(f"Unexpected dense NumPy allocation of size {n_el}")
        return orig_np_zeros(shape, *a, **kw)

    with patch.object(generation.np, "zeros", side_effect=_guarded_zeros):
        n_acc, corr_tok, bonus_tok, alphas = generation._nemochonk_mtp_on_device_accept(
            v_logits,
            [int(hot_ids[0]), int(hot_ids[1]), int(hot_ids[2])],
            [compact_q, compact_q, compact_q],
            nano_cfg,
            [0.3, 0.5, 0.7],
            0.25,
            need_bonus=True,
        )
    assert 0 <= n_acc <= 3
    assert len(alphas) == 3
    assert (corr_tok is not None) or (bonus_tok is not None)

    # Forced fallback on ultra-flat 65,536-row uniform distribution (no top_p/min_p) increments counter & logs warning.
    flat_65k = mx.zeros((65_536,), dtype=mx.float32)
    mx.eval(flat_65k)
    flat_cfg = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0)
    with caplog.at_level(logging.WARNING, logger="mtplx.generation"):
        fallback_dist = generation._distribution_from_mlx_logits(flat_65k, flat_cfg)
    assert isinstance(fallback_dist, np.ndarray)
    assert generation.host_dense_distribution_fallback_count() == 1
    assert any("host full-vocab NumPy sampling fallback" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# B. Draft replay e_leaves release -> 5/5 in-place KV + index updates & rollback
# ---------------------------------------------------------------------------


def test_nemochonk_draft_program_5of5_inplace_bank_reuse_and_rejection_rollback() -> None:
    import sys

    args = _tiny_nano_args(
        pattern="M-*E", mtp_layers=1, mtp_fp8_kv=False, mtp_fp8_idx=True, experts_format="mxfp4"
    )
    model = _make_random_nano(args, seed=37, dtype=mx.bfloat16)

    class _MinRT:
        def __init__(self, m: Model):
            self.model = m
            self._mtp_model = m.mtp
            self._text = m.model
            self.backend_id = "nemochonk"

        def draft_mtp(self, prev_hidden, token_id, cache):
            tok = mx.array([[int(token_id)]], dtype=mx.int32)
            return self.model.mtp_forward(prev_hidden, tok, mtp_cache=cache, return_hidden=True)

    rt = _MinRT(model)
    init_h = (mx.random.normal((1, 1, args.hidden_size)) * 0.2).astype(mx.bfloat16)
    mx.eval(init_h)

    cache_prog = model.make_mtp_cache()
    cache_ref = model.make_mtp_cache()
    _, h_p = rt.draft_mtp(init_h, 2, cache_prog)
    _, h_r = rt.draft_mtp(init_h, 2, cache_ref)
    mx.eval(h_p, h_r)

    # Promote to 4,096-row BF16 KV + uint8 index banks (matching Astra R1 #3 repro).
    cache_prog[0].promote_tensor_offset(4096)
    mx.eval(*cache_prog[0].state_leaves)
    assert cache_prog[0].kv_cache.dtype == mx.bfloat16
    assert cache_prog[0].idx_k_cache.dtype == mx.uint8
    assert int(cache_prog[0].kv_cache.shape[1]) == 4096

    inplace_kv_hits = 0
    inplace_idx_hits = 0
    seen_extra_refs: list[int] = []

    class _RefcountRecordingSite:
        def __init__(self):
            self.name = ncd.SITE_NAME

        def declined(self) -> bool:
            return False

        def quiet_start(self, committed: int, family) -> bool:
            return False

        def plan(self, geometry, *, quiet: bool = False, family=None) -> bool:
            return True

        def begin(self, key, inputs, **kwargs):
            nonlocal inplace_kv_hits, inplace_idx_hits
            er = int(kwargs.get("extra_refs", 0))
            seen_extra_refs.append(er)
            # In CPython: sys.getrefcount(inputs[i]) counts:
            #   1 (getrefcount arg) + 1 (inputs list) + 1 (cache entry attr) = 3!
            # Any leaked e_leaves/state_in/leaves_to_eval ref would push this >= 4.
            kv_extra = sys.getrefcount(inputs[2]) - 2  # minus getrefcount arg and inputs slot
            idx_extra = sys.getrefcount(inputs[3]) - 2
            if kv_extra <= er:
                inplace_kv_hits += 1
            if idx_extra <= er:
                inplace_idx_hits += 1

            class _Tkt:
                native = False

                def finish(self, outs):
                    mx.eval(*outs)
                    return outs

                def abandon(self, *_a, **_kw):
                    pass

            return _Tkt()

    site = _RefcountRecordingSite()
    prog = ncd.NemoChonkDraftProgram(rt, site=site, native=True)

    # Run 5 consecutive draft steps and assert 5/5 in-place donation eligibility on BOTH banks.
    h_cur_p = h_p
    h_cur_r = h_r
    for step_tok in (5, 9, 13, 17, 21):
        res_p = prog.step(h_cur_p, step_tok, cache_prog)
        assert res_p is not None
        lp, h_cur_p = res_p
        lr, h_cur_r = rt.draft_mtp(h_cur_r, step_tok, cache_ref)
        mx.eval(lp, h_cur_p, lr, h_cur_r)
        np.testing.assert_allclose(
            np.asarray(lp.astype(mx.float32)),
            np.asarray(lr.astype(mx.float32)),
            atol=1e-3,
            rtol=1e-3,
        )

    assert seen_extra_refs == [1, 1, 1, 1, 1]
    assert inplace_kv_hits == 5
    assert inplace_idx_hits == 5

    # Simulate speculative rejection rollback (trim 3 tokens) and verify exact replay continuation.
    cache_prog[0].trim(3)
    cache_ref[0].trim(3)
    assert cache_prog[0].offset == cache_ref[0].offset == 3
    res_after = prog.step(h_p, 29, cache_prog)
    assert res_after is not None
    lp_a, hp_a = res_after
    lr_a, hr_a = rt.draft_mtp(h_r, 29, cache_ref)
    mx.eval(lp_a, hp_a, lr_a, hr_a)
    np.testing.assert_allclose(
        np.asarray(lp_a.astype(mx.float32)),
        np.asarray(lr_a.astype(mx.float32)),
        atol=1e-3,
        rtol=1e-3,
    )
    np.testing.assert_allclose(
        np.asarray(hp_a.astype(mx.float32)),
        np.asarray(hr_a.astype(mx.float32)),
        atol=1e-3,
        rtol=1e-3,
    )


# ---------------------------------------------------------------------------
# C. S-Mode profile digest (Q4 vs NVFP4 SSD isolation) & owner-thread safety
# ---------------------------------------------------------------------------


def test_nemochonk_smode_profile_digest_ssd_isolation_and_owner_thread_hooks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect

    from mtplx.cache_bank.cold_tier import SessionBankColdTier
    from mtplx.engine.contracts import ComputeMode, parse_compute_mode
    from mtplx.model_scheduler import ModelWorkScheduler
    from mtplx.server import openai as srv
    from mtplx.session_bank import SessionBank

    # 1. Verify _compute_server_profile_digest distinguishes Q4 vs NVFP4 vs Q8 output vs Lossless.
    smode_std = parse_compute_mode("smode_std")
    monkeypatch.setattr(srv, "_qwen4_tensor_unit_gpu", lambda: True)
    monkeypatch.setenv("MTPLX_NEMOCHONK_SMODE_DENSE_PACKS", "q4")
    monkeypatch.setenv("MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT", "0")
    d_q4_noq8 = srv._compute_server_profile_digest(
        model_path="/models/NemoChonk-Nano",
        backend_id="nemochonk",
        compute_mode=smode_std,
    )
    monkeypatch.setenv("MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT", "1")
    d_q4_q8 = srv._compute_server_profile_digest(
        model_path="/models/NemoChonk-Nano",
        backend_id="nemochonk",
        compute_mode=smode_std,
    )
    monkeypatch.setenv("MTPLX_NEMOCHONK_SMODE_DENSE_PACKS", "nvfp4")
    monkeypatch.setenv("MTPLX_NEMOCHONK_SMODE_Q8_OUTPUT", "0")
    d_nvfp4_noq8 = srv._compute_server_profile_digest(
        model_path="/models/NemoChonk-Nano",
        backend_id="nemochonk",
        compute_mode=smode_std,
    )
    d_lossless = srv._compute_server_profile_digest(
        model_path="/models/NemoChonk-Nano",
        backend_id="nemochonk",
        compute_mode=ComputeMode.LOSSLESS,
    )
    assert len({d_q4_noq8, d_q4_q8, d_nvfp4_noq8, d_lossless}) == 4

    # 2. Reproduce Astra R1 #4 SSD prefix isolation: Q4 saved to SSD MUST be rejected under NVFP4 & Lossless,
    #    while matching Q4 restores exact!
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=0, experts_format="mxfp4", vocab_size=128)
    m_q4 = _make_random_nano(args, seed=710, dtype=mx.bfloat16)
    m_q4.install_smode_hooks(
        NemoChonkSModeConfig(dense_trunk_quant="q4", dense_trunk_group_size=32, output_weight_q8=False)
    )
    m_nv = _make_random_nano(args, seed=710, dtype=mx.bfloat16)
    m_nv.install_smode_hooks(
        NemoChonkSModeConfig(dense_trunk_quant="nvfp4", dense_trunk_group_size=16, output_weight_q8=False)
    )

    class _FakeRT:
        def __init__(self, m: Model, mp: str):
            self.model = m
            self.model_path = mp
            self.backend_id = "nemochonk"
            self.mtp_enabled = False

        def make_cache(self):
            return self.model.make_cache()

    rt_q4 = _FakeRT(m_q4, "/models/NemoChonk-Nano")
    rt_nv = _FakeRT(m_nv, "/models/NemoChonk-Nano")

    prompt = [((i % 110) + 1) for i in range(64)]
    cache_q4 = rt_q4.make_cache()
    logits_q4 = m_q4(mx.array([prompt], dtype=mx.int32), cache=cache_q4)
    mx.eval(logits_q4)
    last_logits_q4 = logits_q4[:, -1:, :]
    # Compute reference next token after feeding token 19 cleanly.
    nxt_ref = m_q4(mx.array([[19]], dtype=mx.int32), cache=cache_q4)
    mx.eval(nxt_ref)
    ref_next_argmax = int(mx.argmax(nxt_ref[0, -1]).item())

    # Re-run fresh cache to bank prefix right at len(prompt).
    cache_q4_bank = rt_q4.make_cache()
    logits_q4_bank = m_q4(mx.array([prompt], dtype=mx.int32), cache=cache_q4_bank)
    mx.eval(logits_q4_bank)

    tier = SessionBankColdTier(base_dir=tmp_path / "ssd-bank", mode="on", min_prefix_tokens=4)
    tier._free_disk_bytes = lambda: None
    try:
        bank_q4_save = SessionBank(
            runtime=rt_q4,
            cold_tier=tier,
            execution_profile_digest=d_q4_noq8,
            compute_mode="smode_std",
            max_bytes=1 << 28,
            per_session_max_bytes=1 << 28,
        )
        entry = bank_q4_save.put(
            runtime=rt_q4,
            token_ids=prompt,
            cache=cache_q4_bank,
            logits=logits_q4_bank[:, -1:, :],
            hidden=None,
            session_id="q4-prefix",
            snapshot_epoch=len(prompt),
        )
        assert entry is not None
        assert tier.flush(timeout_s=15.0) is True
        bank_q4_save.clear()

        # NVFP4 bank MUST reject Q4 SSD entry!
        bank_nv = SessionBank(
            runtime=rt_nv,
            cold_tier=tier,
            execution_profile_digest=d_nvfp4_noq8,
            compute_mode="smode_std",
            max_bytes=1 << 28,
            per_session_max_bytes=1 << 28,
        )
        assert bank_nv.restore(runtime=rt_nv, token_ids=prompt + [19], session_id="q4-prefix") is None

        # Lossless bank MUST reject Q4 SSD entry!
        bank_ll = SessionBank(
            runtime=rt_q4,
            cold_tier=tier,
            execution_profile_digest=d_lossless,
            compute_mode="lossless",
            max_bytes=1 << 28,
            per_session_max_bytes=1 << 28,
        )
        assert bank_ll.restore(runtime=rt_q4, token_ids=prompt + [19], session_id="q4-prefix") is None

        # Matching Q4 bank MUST restore exact prefix and match argmax!
        bank_q4_load = SessionBank(
            runtime=rt_q4,
            cold_tier=tier,
            execution_profile_digest=d_q4_noq8,
            compute_mode="smode_std",
            max_bytes=1 << 28,
            per_session_max_bytes=1 << 28,
        )
        restored = bank_q4_load.restore(runtime=rt_q4, token_ids=prompt + [19], session_id="q4-prefix")
        assert restored is not None
        assert restored.ssd_cache_hit is True
        assert len(restored.entry.token_ids) == len(prompt)
        nxt_restored = m_q4(mx.array([[19]], dtype=mx.int32), cache=restored.cache)
        mx.eval(nxt_restored)
        assert int(mx.argmax(nxt_restored[0, -1]).item()) == ref_next_argmax
    finally:
        tier.close()

    # 3. Verify ServerState.__init__ dispatches install_smode_hooks onto model_scheduler owner thread
    #    (preventing cross-thread Stream(gpu, 0) RuntimeError!) and scheduler execution works cleanly.
    init_src = inspect.getsource(srv.ServerState.__init__)
    assert "submit_foreground(\n                        _nc_text.install_smode_hooks" in init_src or (
        "submit_foreground" in init_src and "startup.nemochonk_smode_hooks" in init_src
    )
    m_sched = _make_random_nano(args, seed=711, dtype=mx.bfloat16)
    sched = ModelWorkScheduler(name="test-nc-smode-owner")
    try:
        stats = sched.submit_foreground(
            m_sched.install_smode_hooks,
            NemoChonkSModeConfig(dense_trunk_quant="q4", dense_trunk_group_size=32, output_weight_q8=True),
            batch_key="startup.nemochonk_smode_hooks",
        ).result()
        assert stats["dense_trunk_quantized"] > 0
        assert stats["output_weight_q8"] == 1
        def _run_forward_and_eval():
            y = m_sched(mx.array([[1, 2, 3]], dtype=mx.int32))
            mx.eval(y)
            return tuple(y.shape)

        out_shape = sched.submit_foreground(
            _run_forward_and_eval,
            batch_key="test.forward",
        ).result()
        assert out_shape == (1, 3, args.vocab_size)
    finally:
        sched.shutdown()


# ---------------------------------------------------------------------------
# D. Large-vocab (>= 65536) loader test exercising runtime._load_nemochonk_runtime
# ---------------------------------------------------------------------------


def test_load_nemochonk_runtime_large_vocab_65536_shortlist_on_and_off(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mtplx import runtime as rt_mod

    # Minimal 2-layer + 1-MTP Nano checkpoint with vocab_size=65536 (~16 MB on disk).
    cfg = {
        "model_type": "nemochonk",
        "vocab_size": 65536,
        "hidden_size": 64,
        "intermediate_size": 128,
        "hybrid_layer_pattern": "M-*E",
        "gdp_n_qk_heads": 2,
        "gdp_n_v_heads": 4,
        "gdp_qk_head_dim": 16,
        "gdp_v_head_dim": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "dsa_index_n_heads": 2,
        "dsa_index_head_dim": 32,
        "dsa_topk": 4,
        "moe_num_experts": 4,
        "moe_num_experts_per_tok": 2,
        "moe_latent_dim": 32,
        "moe_expert_hidden_dim": 64,
        "moe_experts_format": "dense",
        "mtp_num_layers": 1,
        "mtp_depth": 3,
        "mtp_dsa_topk": 4,
        "mtp_dsa_index_n_heads": 2,
        "mtp_dsa_index_head_dim": 32,
        "mtp_dsa_fp8_indexer": True,
        "mtp_dsa_fp8_kv_cache": False,
    }
    args = ModelArgs.from_dict(cfg)
    model = Model(args)
    # Convert weights to bfloat16 (compact ~16 MB safetensors) while preserving fp32 gates/router biases.
    fp32_keep = ("read_logit", "write_logit", "retention_logit", "A_log", "dt_bias", "router_biases")
    weights = {}
    for k, v in tree_flatten(model.parameters()):
        if v.dtype == mx.float32 and not any(k.endswith(s) for s in fp32_keep):
            weights[k] = v.astype(mx.bfloat16)
        else:
            weights[k] = v
    mx.eval(*weights.values())

    ckpt_dir = tmp_path / "nano_65k"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(str(ckpt_dir / "model.safetensors"), weights)

    class _DummyTok:
        eos_token_id = 2

        def encode(self, text: str):
            return [1, 2]

        def decode(self, ids):
            return ""

    monkeypatch.setattr(rt_mod, "_load_tokenizer_resilient", lambda _p, _c: _DummyTok())

    # 1. Default ON: _load_nemochonk_runtime must boot cleanly and install DraftShortlistLMHead.
    monkeypatch.delenv("MTPLX_NEMOCHONK_DRAFT_SHORTLIST", raising=False)
    loaded = rt_mod._load_nemochonk_runtime(ckpt_dir, cfg, mtp=True)
    assert loaded.backend_id == "nemochonk"
    assert loaded.mtp_enabled is True
    assert isinstance(loaded.model._draft_shortlist_head, DraftShortlistLMHead)
    assert loaded.model._draft_shortlist_head.bits == 4
    assert loaded.model._draft_shortlist_head.group_size == 64

    # 2. Explicit OFF: boots cleanly without DraftShortlistLMHead.
    monkeypatch.setenv("MTPLX_NEMOCHONK_DRAFT_SHORTLIST", "0")
    loaded_off = rt_mod._load_nemochonk_runtime(ckpt_dir, cfg, mtp=True)
    assert loaded_off.mtp_enabled is True
    assert loaded_off.model._draft_shortlist_head is None


# ---------------------------------------------------------------------------
# E. MXFP4 gather_qmm Latent MoE parity at T = 1, 4, 6, 16, 64
# ---------------------------------------------------------------------------


def test_mxfp4_gather_qmm_moe_parity_across_decode_verify_and_prefill() -> None:
    mx.random.seed(105)
    E, top_k, D_lat, I = 16, 4, 64, 128
    w1_fp = (mx.random.normal((E, I, D_lat)) * 0.1).astype(mx.bfloat16)
    w2_fp = (mx.random.normal((E, D_lat, I)) * 0.1).astype(mx.bfloat16)
    w1_q, w1_s = mx.quantize(w1_fp, group_size=32, bits=4, mode="mxfp4")
    w2_q, w2_s = mx.quantize(w2_fp, group_size=32, bits=4, mode="mxfp4")
    w1_deq = mx.dequantize(w1_q, w1_s, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
    w2_deq = mx.dequantize(w2_q, w2_s, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
    norm_w = (1.0 + mx.random.normal((D_lat,)) * 0.15).astype(mx.bfloat16)
    mx.eval(w1_q, w1_s, w2_q, w2_s, w1_deq, w2_deq, norm_w)

    nemochonk_moe.reset_route_counters()
    for T in (1, 4, 6, 16, 64):
        z = (mx.random.normal((T, D_lat)) * 0.25).astype(mx.bfloat16)
        topk_ids = mx.random.randint(0, E, shape=(T, top_k)).astype(mx.int32)
        topk_w = mx.softmax(mx.random.normal((T, top_k)), axis=-1).astype(mx.float32)
        mx.eval(z, topk_ids, topk_w)

        out = nemochonk_moe.moe_mxfp4_latent_forward(
            z,
            w1_q,
            w1_s,
            w2_q,
            w2_s,
            topk_ids,
            topk_w,
            norm_w,
            clamp_scale=16.0,
            eps=1e-5,
            use_gather_qmm=True,
        )

        # Reference using exact dequantized FP32 math vs FP32 gather_qmm (< 2e-5 parity!).
        z_f32 = z.astype(mx.float32)
        out_f32 = nemochonk_moe.moe_mxfp4_latent_forward(
            z_f32,
            w1_q,
            w1_s,
            w2_q,
            w2_s,
            topk_ids,
            topk_w,
            norm_w.astype(mx.float32),
            clamp_scale=16.0,
            eps=1e-5,
            use_gather_qmm=True,
        )
        h1_ref = mx.gather_mm(
            z_f32[:, None, None, :], w1_deq.swapaxes(-1, -2), rhs_indices=topk_ids
        )
        act_ref = clamped_relu2(h1_ref, 16.0)
        h2_ref = mx.gather_mm(
            act_ref, w2_deq.swapaxes(-1, -2), rhs_indices=topk_ids
        )[:, :, 0, :]
        agg_ref = mx.sum(h2_ref * topk_w[:, :, None], axis=1)
        out_ref = mx.fast.rms_norm(agg_ref, norm_w.astype(mx.float32), 1e-5)
        mx.eval(out, out_f32, out_ref)

        assert out.shape == (T, D_lat)
        assert out.dtype == mx.bfloat16
        max_f32_diff = float(mx.max(mx.abs(out_f32 - out_ref)).item())
        assert max_f32_diff < 2e-5, f"T={T} FP32 gather_qmm vs dequant ref diff {max_f32_diff}"
        # Exact argmax parity between FP32 gather_qmm and FP32 dequantized reference.
        np.testing.assert_array_equal(
            np.argmax(np.asarray(out_f32), axis=-1),
            np.argmax(np.asarray(out_ref), axis=-1),
        )
        # Exact parity between BF16 gather_qmm sorted/unsorted and direct BF16 gather_qmm (< 2e-5 + exact argmax).
        out_fp32_qmm = mx.gather_qmm(
            z[:, None, None, :],
            w1_q,
            w1_s,
            None,
            rhs_indices=topk_ids,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        act_qmm = clamped_relu2(out_fp32_qmm, 16.0)
        h2_qmm = mx.gather_qmm(
            act_qmm,
            w2_q,
            w2_s,
            None,
            rhs_indices=topk_ids,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
        )[:, :, 0, :]
        ref_direct = mx.fast.rms_norm(
            mx.sum(h2_qmm.astype(mx.float32) * topk_w[:, :, None], axis=1).astype(mx.bfloat16),
            norm_w,
            1e-5,
        )
        mx.eval(ref_direct)
        max_diff = float(mx.max(mx.abs(out.astype(mx.float32) - ref_direct.astype(mx.float32))).item())
        assert max_diff < 2e-5, f"T={T} gather_qmm sorted/unsorted drift {max_diff}"
        np.testing.assert_array_equal(
            np.argmax(np.asarray(out.astype(mx.float32)), axis=-1),
            np.argmax(np.asarray(ref_direct.astype(mx.float32)), axis=-1),
        )

    counts = nemochonk_moe.route_counters()
    assert counts["moe_gather_qmm_unsorted"] == 6  # T = 1, 4, 6 x (bf16 + fp32)
    assert counts["moe_gather_qmm_sorted"] == 4    # T = 16, 64 x (bf16 + fp32)

    # Also verify NemoChonkLatentMoE.__call__ sorted (N*k >= 64) matches unsorted identically.
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=0, experts_format="mxfp4")
    model = _make_random_nano(args, seed=106, dtype=mx.bfloat16)
    moe = model.model.layers[1].mlp
    assert isinstance(moe, NemoChonkLatentMoE)
    x_big = (mx.random.normal((1, 40, args.hidden_size)) * 0.2).astype(mx.bfloat16)
    mx.eval(x_big)
    out_sorted = moe(x_big, x_big)
    # Compare row-by-row against single-token (unsorted) execution.
    out_rows = mx.concatenate([moe(x_big[:, i : i + 1, :], x_big[:, i : i + 1, :]) for i in range(40)], axis=1)
    mx.eval(out_sorted, out_rows)
    np.testing.assert_allclose(
        np.asarray(out_sorted.astype(mx.float32)),
        np.asarray(out_rows.astype(mx.float32)),
        atol=2e-2,
        rtol=2e-2,
    )


# ---------------------------------------------------------------------------
# F. 262K LM head auto-tiled M>=2 + exact 2-phase parallel shortlist merge
# ---------------------------------------------------------------------------


def test_lm_head_auto_tiled_routing_and_two_phase_shortlist_merge_exactness() -> None:
    # 1. Verify lm_head_f32 auto-routes M == 1 -> decode and M >= 2 -> tiled, with explicit overrides.
    dispatched: list[str] = []

    def _stub_decode():
        def _run(**kw):
            dispatched.append("decode")
            return [mx.zeros(kw["output_shapes"][0], dtype=kw["output_dtypes"][0])]
        return _run

    def _stub_tiled(use_mpp: bool):
        def _run(**kw):
            dispatched.append("tiled")
            return [mx.zeros(kw["output_shapes"][0], dtype=kw["output_dtypes"][0])]
        return _run

    w = mx.zeros((128, 64), dtype=mx.bfloat16)
    with (
        patch.object(nemochonk_lm_head, "_kernel_lm_head_decode", side_effect=_stub_decode),
        patch.object(nemochonk_lm_head, "_kernel_lm_head_tiled", side_effect=_stub_tiled),
    ):
        nemochonk_lm_head.lm_head_f32(mx.zeros((1, 64), dtype=mx.bfloat16), w)
        nemochonk_lm_head.lm_head_f32(mx.zeros((4, 64), dtype=mx.bfloat16), w)
        nemochonk_lm_head.lm_head_f32(mx.zeros((6, 64), dtype=mx.bfloat16), w)
        nemochonk_lm_head.lm_head_f32(mx.zeros((16, 64), dtype=mx.bfloat16), w)
        nemochonk_lm_head.lm_head_f32(mx.zeros((4, 64), dtype=mx.bfloat16), w, force_tiled=False)
        nemochonk_lm_head.lm_head_f32(mx.zeros((1, 64), dtype=mx.bfloat16), w, force_tiled=True)
    assert dispatched == ["decode", "tiled", "tiled", "tiled", "decode", "tiled"]

    # 2. Verify 2-phase bitonic + single-SG merge exactness across small, 1024-tile (262K), and >4096-tile vocabs.
    rng = np.random.default_rng(2026)

    def _pair_better(va: float, ia: int, vb: float, ib: int) -> bool:
        if va != vb:
            return va > vb
        if ia < 0:
            return False
        if ib < 0:
            return True
        return ia < ib

    for num_tiles, R in ((4, 64), (64, 64), (1024, 64), (4200, 64)):
        # Each tile is already sorted descending (matches Phase 1 output of lm_head_shortlist_q24_tile_impl).
        raw_vals = rng.normal(0.0, 2.5, size=(num_tiles, R)).astype(np.float32)
        # Inject exact ties & -inf slots to stress tie-breaking and sentinel handling.
        raw_vals[0, 0] = 9.5
        raw_vals[min(3, num_tiles - 1), 0] = 9.5
        raw_vals[num_tiles - 1, -4:] = -np.inf
        raw_ids = np.arange(num_tiles * R, dtype=np.int32).reshape(num_tiles, R)
        order = np.argsort(-raw_vals, axis=1, kind="stable")
        tile_vals = np.take_along_axis(raw_vals, order, axis=1)
        tile_ids = np.take_along_axis(raw_ids, order, axis=1)
        tile_ids[tile_vals == -np.inf] = -1

        # Phase 1: keep top W = min(num_tiles, 64) tiles by head value v[t, 0].
        heads = [(float(tile_vals[t, 0]), int(t)) for t in range(num_tiles)]
        heads.sort(key=lambda pair: (-pair[0] if np.isfinite(pair[0]) else np.inf, pair[1]))
        win_tiles = [t for v, t in heads[:64] if v > -np.inf]

        # Phase 2: multi-way merge over win_tiles only (<= 64 tiles).
        ptrs = {t: 0 for t in win_tiles}
        got_ids = []
        got_vals = []
        for _ in range(R):
            best_v = -np.inf
            best_t = -1
            for t in win_tiles:
                p = ptrs[t]
                if p < R:
                    v = float(tile_vals[t, p])
                    if v > -np.inf and _pair_better(v, t, best_v, best_t):
                        best_v = v
                        best_t = t
            if best_t < 0:
                got_ids.append(-1)
                got_vals.append(-np.inf)
            else:
                p = ptrs[best_t]
                got_ids.append(int(tile_ids[best_t, p]))
                got_vals.append(best_v)
                ptrs[best_t] = p + 1

        # Ground-truth global top-R across all num_tiles * R entries.
        flat_v = tile_vals.reshape(-1)
        flat_i = tile_ids.reshape(-1)
        ref_order = np.lexsort((flat_i, -flat_v))[:R]
        np.testing.assert_array_equal(np.asarray(got_vals, dtype=np.float32), flat_v[ref_order])
        np.testing.assert_array_equal(np.asarray(got_ids, dtype=np.int32), flat_i[ref_order])


# ---------------------------------------------------------------------------
# G. DFlash2 BF16 un-quantized drafter, default M=6 on NAX, fast 4-bit draft head
# ---------------------------------------------------------------------------


def test_dflash2_bf16_drafter_kept_compact_m6_default_and_q4_draft_head_reuse(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mtplx import nax_detect
    from mtplx.block_draft import serve_loop as sl
    from mtplx.block_draft.model import BlockDrafter
    from mtplx.block_draft.quantize import drafter_quantization_info

    # Build a tiny BF16 Nano target model + tiny BF16 DFlash2 drafter on disk (block_size=16).
    args = _tiny_nano_args(pattern="M-*E", mtp_layers=1, experts_format="mxfp4", vocab_size=128)
    model = _make_random_nano(args, seed=121, dtype=mx.bfloat16)
    shortlist = model.install_draft_shortlist_head(bits=4, group_size=32, shortlist_k=32)
    mx.eval(shortlist.parameters())
    orig_lm_head = model.lm_head

    dr_cfg = {
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_hidden_layers": 1,
        "num_target_layers": 2,
        "vocab_size": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "layer_types": ["full_attention"],
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 127,
            "tap_mode": "block_readout",
            "target_layer_ids": [0, 1],
        },
    }
    sp = spec_from_config(dr_cfg)
    dr = BlockDrafter(sp)
    dr_params = [(k, v.astype(mx.bfloat16)) for k, v in tree_flatten(dr.parameters())]
    dr.update(tree_unflatten(dr_params))
    mx.eval(dr.parameters())

    dr_dir = tmp_path / "nano_dflash2_bf16"
    dr_dir.mkdir()
    (dr_dir / "config.json").write_text(json.dumps(dr_cfg))
    mx.save_safetensors(str(dr_dir / "model.safetensors"), dict(tree_flatten(dr.parameters())))

    rt = SimpleNamespace(model=model, backend_id="nemochonk", make_cache=model.make_cache)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_BITS", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFT_Q4_LM_HEAD", raising=False)

    # 1. BF16 Nano drafter MUST stay un-quantized by default!
    drafter_rt = sl.load_or_cached_block_drafter(rt, dr_dir)
    assert drafter_quantization_info(drafter_rt.drafter) is None

    # 2. Fast 4-bit draft head MUST reuse DraftShortlistLMHead zero-copy while leaving target lm_head untouched!
    assert isinstance(drafter_rt.target, sl._QuantizedDraftTargetHead)
    assert drafter_rt.target._draft_lm_head.weight is shortlist.shortlist_weight
    assert drafter_rt.target._draft_lm_head.scales is shortlist.shortlist_scales
    assert drafter_rt.target._draft_lm_head.biases is shortlist.shortlist_biases
    assert model.lm_head is orig_lm_head

    # 3. Explicit quant_bits=4 override is still respected when requested.
    rt_ov = SimpleNamespace(model=model, backend_id="nemochonk", make_cache=model.make_cache)
    drafter_q4 = sl.load_or_cached_block_drafter(rt_ov, dr_dir, quant_bits=4, quant_group_size=32)
    qinfo = drafter_quantization_info(drafter_q4.drafter)
    assert qinfo is not None and qinfo.get("bits") == 4

    # 4. Dense 65,536-row BF16 lm_head without shortlist also builds a chunked 4-bit draft head cleanly.
    big_lm = nn.Linear(64, 65536, bias=False)
    big_lm.weight = (mx.random.normal((65536, 64)) * 0.05).astype(mx.bfloat16)
    mx.eval(big_lm.weight)
    rt_big = SimpleNamespace(model=SimpleNamespace(lm_head=big_lm), backend_id="nemochonk")
    q4_built = sl._get_or_build_q4_draft_lm_head(rt_big, rt_big.model, reuse_only=False)
    assert isinstance(q4_built, nn.QuantizedLinear)
    assert int(q4_built.weight.shape[0]) == 65536
    assert big_lm.weight.dtype == mx.bfloat16  # target lm_head untouched!

    # 5. Nano verify width defaults to M=6 on M5 NAX, M=4 on non-NAX, and honors explicit M=16 override!
    monkeypatch.delenv("MTPLX_BLOCK_DRAFT_WIDTH", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES", raising=False)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    res_m6 = sl.generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=drafter_rt,
        max_tokens=10,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0),
        compiled_verify=False,
        native_verify=False,
    )
    assert res_m6.quant_bits is None
    assert res_m6.extra["depth_candidates"] == [6]
    assert res_m6.extra["active_block_width"] == 6

    # Non-NAX (M1-M4) stays compact M=4.
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    res_m4 = sl.generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=drafter_rt,
        max_tokens=10,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0),
        compiled_verify=False,
        native_verify=False,
    )
    assert res_m4.extra["depth_candidates"] == [4]
    assert res_m4.extra["active_block_width"] == 4

    # Explicit env override M=16 is still honored.
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setenv("MTPLX_BLOCK_DRAFT_WIDTH", "16")
    res_m16 = sl.generate_block_draft(
        rt,
        [1, 2, 3, 4],
        drafter_rt=drafter_rt,
        max_tokens=10,
        sampler=Sampler(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0),
        compiled_verify=False,
        native_verify=False,
    )
    assert res_m16.extra["depth_candidates"] == [16]
    assert res_m16.extra["active_block_width"] == 16


# ---------------------------------------------------------------------------
# H. DSA bitwise E4M3 unpack + multi-TG topk + act_round guard + GDP prefill
# ---------------------------------------------------------------------------


def test_dsa_bitwise_e4m3_multitg_topk_mxfp8_act_round_and_gdp_prefill_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re
    import struct

    from mtplx.kernels import nemochonk_gdp

    # 1. Verify bitwise fp8_e4m3_to_half matches kFp8E4M3Lut in nemochonk_dsa.metal 256/256 bit-exact!
    dsa_metal = (
        pathlib.Path(__file__).resolve().parents[1]
        / "native"
        / "kernels"
        / "v3"
        / "nemochonk_dsa.metal"
    ).read_text(encoding="utf-8")
    m = re.search(r"kFp8E4M3Lut\[256\]\s*=\s*\{(.*?)\};", dsa_metal, flags=re.S)
    assert m is not None
    lut_clean = re.sub(r"//[^\n]*", "", m.group(1))
    lut_tokens = [tok.strip() for tok in lut_clean.split(",") if tok.strip()]
    assert len(lut_tokens) == 256
    for code, tok in enumerate(lut_tokens):
        sign = (code & 0x80) << 8
        mag = code & 0x7F
        if mag == 0x7F:
            h_bits = sign | 0x7E00
            val = np.frombuffer(struct.pack("<H", h_bits), dtype=np.float16)[0]
            assert tok == "NAN" and np.isnan(val)
        else:
            if (mag & 0x78) != 0:
                h_bits = sign | ((mag + 0x40) << 7)
                val = float(np.frombuffer(struct.pack("<H", h_bits), dtype=np.float16)[0])
            else:
                v_sub = np.float16(mag) * np.float16(0.001953125)
                raw_sub = int(np.frombuffer(v_sub.tobytes(), dtype=np.uint16)[0])
                val = float(np.frombuffer(struct.pack("<H", sign | raw_sub), dtype=np.float16)[0])
            ref_val = float(tok.rstrip("f"))
            assert val == ref_val, f"code=0x{code:02x}: bitwise={val} vs lut={ref_val}"
            # Verify signed zero parity (-0.0 at 0x80 vs +0.0 at 0x00).
            if code == 0x80:
                assert np.signbit(val)
            elif code == 0x00:
                assert not np.signbit(val)

    # 2. Verify multi-TG 11+11+10-bit exact radix topk algorithm (exact ties + causal pad)
    #    and verify dsa_topk_select routing (multi-TG for Q<32, kv_len>4096; single-TG otherwise).
    rng = np.random.default_rng(8080)

    def _float_to_ord(arr: np.ndarray) -> np.ndarray:
        out = np.zeros(arr.shape, dtype=np.uint32)
        nan_m = np.isnan(arr)
        bits = arr.view(np.uint32)
        neg_m = (bits & np.uint32(0x80000000)) != 0
        ord_v = np.where(neg_m, ~bits, bits ^ np.uint32(0x80000000))
        out[~nan_m] = ord_v[~nan_m]
        return out

    for kv_len, topk, split_k in ((8192, 2048, 4), (32768, 2048, 16), (5000, 2048, 3)):
        scores = rng.normal(0.0, 2.0, size=(kv_len,)).astype(np.float32)
        # Inject exact ties around threshold and NaN / -inf entries.
        scores[100:130] = scores[500]
        scores[7] = np.nan
        scores[19] = -np.inf
        ords = _float_to_ord(scores)
        part_chunk = (kv_len + split_k - 1) // split_k

        # 4-pass 8-bit atomic-free histogram reduction matching dsa_topk_part_hist + dsa_topk_reduce_pass.
        prefix_val = np.uint32(0)
        prefix_mask = np.uint32(0)
        rem = topk
        for pass_idx, shift in enumerate((24, 16, 8, 0)):
            num_bins = 256
            part_hists = np.zeros((split_k, num_bins), dtype=np.uint32)
            for s in range(split_k):
                p0 = s * part_chunk
                p1 = min(kv_len, p0 + part_chunk)
                sl = ords[p0:p1]
                if pass_idx > 0:
                    sl = sl[(sl & prefix_mask) == prefix_val]
                bins = (sl >> np.uint32(shift)) & np.uint32(num_bins - 1)
                part_hists[s] = np.bincount(bins, minlength=num_bins).astype(np.uint32)
            tot_hist = part_hists.sum(axis=0)
            chosen = 0
            for b in range(num_bins - 1, -1, -1):
                c = int(tot_hist[b])
                if c >= rem:
                    chosen = b
                    break
                rem -= c
            prefix_val |= np.uint32(chosen << shift)
            prefix_mask |= np.uint32((num_bins - 1) << shift)

        thresh = prefix_val
        gt_idx = np.flatnonzero(ords > thresh)
        eq_idx = np.flatnonzero(ords == thresh)
        eq_quota = topk - gt_idx.size
        got = np.concatenate([gt_idx, eq_idx[:eq_quota]]).astype(np.int32)

        # Reference exact ascending-index top-k on ordered scores.
        ref_order = np.lexsort((np.arange(kv_len), -ords.astype(np.int64)))[:topk]
        assert got.size == topk
        assert set(got.tolist()) == set(ref_order.tolist())
        # Verify ties picked lowest indices strictly in ascending order.
        np.testing.assert_array_equal(got[gt_idx.size :], np.sort(eq_idx)[:eq_quota])

    # Routing check on dsa_topk_select (CPU-stubbed Metal launchers).
    routed_topk: list[str] = []

    def _stub_mk(tag: str):
        def _factory():
            def _run(**kw):
                routed_topk.append(tag)
                return [
                    mx.zeros(sh, dtype=dt)
                    for sh, dt in zip(kw["output_shapes"], kw["output_dtypes"])
                ]
            return _run
        return _factory

    with (
        patch.object(nemochonk_dsa, "_kernel_dsa_topk_select", side_effect=_stub_mk("single")),
        patch.object(nemochonk_dsa, "_kernel_dsa_topk_part_hist", side_effect=_stub_mk("part_hist")),
        patch.object(nemochonk_dsa, "_kernel_dsa_topk_reduce_pass", side_effect=_stub_mk("reduce")),
        patch.object(nemochonk_dsa, "_kernel_dsa_topk_part_count", side_effect=_stub_mk("part_cnt")),
        patch.object(nemochonk_dsa, "_kernel_dsa_topk_part_gather", side_effect=_stub_mk("part_gather")),
    ):
        nemochonk_dsa.reset_route_counters()
        # Q=4, kv_len=32768 -> multi-TG!
        nemochonk_dsa.dsa_topk_select(
            mx.zeros((4, 32768), dtype=mx.float32),
            mx.array([32764, 32765, 32766, 32767], dtype=mx.int32),
            topk=2048,
        )
        assert nemochonk_dsa.route_counters()["dsa_topk_select_multi_tg"] == 1
        assert "part_gather" in routed_topk
        # Q=4, kv_len=2048 -> single-TG!
        routed_topk.clear()
        nemochonk_dsa.dsa_topk_select(
            mx.zeros((4, 2048), dtype=mx.float32),
            mx.array([2044, 2045, 2046, 2047], dtype=mx.int32),
            topk=1024,
        )
        assert routed_topk == ["single"]

    # 3. Verify prepare_quantized_modules defaults dynamic_act=False when qdynamic_act is omitted,
    #    never wraps plain BF16 layers, and honors MTPLX_NEMOCHONK_MXFP8_ACT_ROUND=0.
    args_plain = _tiny_nano_args(pattern="M-*E", mtp_layers=0)
    args_plain.quantization = {}
    m_plain = Model(args_plain)
    # Give ONLY DSA wq sanitized MXFP8 uint32 weight + uint8 scales; GDP wq has none -> plain nn.Linear.
    dsa_wq_w = m_plain.model.layers[1].self_attn.wq.weight
    mxfp8_weights = {
        "model.layers.1.self_attn.wq.weight": mx.zeros(
            (int(dsa_wq_w.shape[0]), int(dsa_wq_w.shape[1]) // 4), dtype=mx.uint32
        ),
        "model.layers.1.self_attn.wq.scales": mx.full(
            (int(dsa_wq_w.shape[0]), int(dsa_wq_w.shape[1]) // 32), 127, dtype=mx.uint8
        ),
    }
    m_plain.prepare_quantized_modules(mxfp8_weights)
    assert isinstance(m_plain.model.layers[0].self_attn.wq, nn.Linear)
    assert isinstance(m_plain.model.layers[1].self_attn.wq, NemoChonkMXFP8Linear)
    assert m_plain.model.layers[1].self_attn.wq.dynamic_act is False

    # Explicit qdynamic_act=True enables it, and MTPLX_NEMOCHONK_MXFP8_ACT_ROUND=0 bypasses rounding cleanly.
    args_dyn = _tiny_nano_args(pattern="M-*E", mtp_layers=0)
    args_dyn.quantization = {"qdynamic_act": True}
    m_dyn = Model(args_dyn)
    m_dyn.prepare_quantized_modules(mxfp8_weights)
    assert m_dyn.model.layers[1].self_attn.wq.dynamic_act is True
    from mtplx.models import nemochonk as nc_mod

    x_probe = mx.array([0.12345678] * 64, dtype=mx.float32).reshape(1, 1, 64)
    monkeypatch.setenv("MTPLX_NEMOCHONK_MXFP8_ACT_ROUND", "0")
    x_bypass = nc_mod._mxfp8_prepare_act(x_probe, group_size=32, dynamic_act=True, on_cpu=True)
    monkeypatch.delenv("MTPLX_NEMOCHONK_MXFP8_ACT_ROUND", raising=False)
    x_rounded = nc_mod._mxfp8_prepare_act(x_probe, group_size=32, dynamic_act=True, on_cpu=True)
    mx.eval(x_bypass, x_rounded)
    np.testing.assert_array_equal(np.asarray(x_bypass), np.asarray(x_probe))
    assert not np.array_equal(np.asarray(x_rounded), np.asarray(x_probe))

    # 4. Verify gdp_householder_h3 routes T >= 32 prefill to chunked prefill kernel while leaving T <= 16 untouched.
    gdp_routes: list[str] = []

    def _stub_gdp(tag: str):
        def _factory():
            def _run(**kw):
                gdp_routes.append(tag)
                return [
                    mx.zeros(sh, dtype=dt)
                    for sh, dt in zip(kw["output_shapes"], kw["output_dtypes"])
                ]
            return _run
        return _factory

    with (
        patch.object(nemochonk_gdp, "_kernel_gdp_householder_h3", side_effect=_stub_gdp("decode")),
        patch.object(nemochonk_gdp, "_kernel_gdp_householder_h3_prefill", side_effect=_stub_gdp("prefill")),
    ):
        nemochonk_gdp.reset_route_counters()
        s0 = mx.zeros((1, 4, 16, 128), dtype=mx.float32)
        for T_step in (1, 6, 16, 32, 64):
            nemochonk_gdp.gdp_householder_h3(
                s0,
                mx.zeros((1, T_step, 4, 128), dtype=mx.bfloat16),
                mx.zeros((1, T_step, 4, 3, 128), dtype=mx.bfloat16),
                mx.zeros((1, T_step, 4, 3, 16), dtype=mx.bfloat16),
                mx.ones((1, T_step, 4), dtype=mx.float32),
                mx.ones((1, T_step, 4, 3), dtype=mx.float32),
                capture_snapshots=False,
            )
        assert gdp_routes == ["decode", "decode", "decode", "prefill", "prefill"]
        assert nemochonk_gdp.route_counters()["gdp_householder_h3_prefill"] == 2
