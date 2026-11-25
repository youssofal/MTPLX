"""Tests for Inkling 2 Mini under `--scheduler-mode ar_batch` (issue #715).

Covers:
- `temporal_order_kv` parity across `WindowCache` (1-arg `_temporal_order(v)`)
  and `BatchRotatingKVCache` (0-arg in-place `_temporal_order()`), without
  mutating `BatchRotatingKVCache` state.
- Inkling `Layer.attention` and full `Model` execution with `BatchRotatingKVCache`,
  `BatchKVCache`, and `ArraysCache` (including ragged right-padded prefills,
  chunked prefill, `finalize()`, per-row left-padding masks, global log-scaling
  with `(B,)` offsets, and decode rotating past `sliding_window_size`).
- End-to-end `mlx_lm.generate.BatchGenerator` parity against solo `WindowCache`
  execution for B=1 and concurrent B=2 (equal and ragged prompt lengths).
- `_temporal_order` helper compatibility in `fast/round_program.py` and
  `fast/state.py`.
"""

from __future__ import annotations

import importlib
import mlx.core as mx
import pytest
from mlx_lm.models.cache import (
    ArraysCache,
    BatchKVCache,
    BatchRotatingKVCache,
    KVCache,
)

from mtplx.models.inkling.cache import WindowCache
from mtplx.models.inkling.model import Model, temporal_order_kv
from mtplx.models.inkling.precision import AffineWeight


def _affine_experts(shape, key, *, bits=4, group_size=32, dtype=mx.float32):
    w = (mx.random.normal(shape, key=key) * 0.08).astype(dtype)
    codes, scales, biases = mx.quantize(w, group_size=group_size, bits=bits)
    return AffineWeight(codes, scales, biases, bits=bits, group_size=group_size)


def _tiny_inkling_model(*, sliding_window_size: int = 8, dtype=mx.float32, seed: int = 17):
    """Build a tiny synthetic Inkling 2 Mini Model exercising sliding + global
    layers, loop passes + cross-pass controllers, static + dynamic short convs,
    and quantized MoE experts."""
    d_model = 64
    q_heads = 4
    kv_heads = 2
    head_dim = 16
    rel_dim = 4
    extent = 16
    conv_size = 4
    n_experts = 4
    inter = 64
    ctrl_rank = 16
    vocab = 64

    config = {
        "model_type": "inkling2_loop",
        "text_config": {
            "num_hidden_layers": 4,
            "local_layer_ids": [0, 1, 3],
            "loop_config": {"core_start": 1, "core_end": 3, "num_passes": 2},
            "n_layers_per_attn_res_block": 2,
            "rms_norm_eps": 1e-6,
            "sliding_window_size": sliding_window_size,
            "num_experts_per_tok": 2,
            "route_scale": 1.0,
            "mlp_gate_softcap": 15.0,
            "mlp_up_softcap": 15.0,
            "qk_l2_clip_threshold": 20.0,
            "rel_l2_clip_threshold": 8.0,
            "use_value_norm_no_gamma": True,
            "log_scaling_alpha": 0.15,
            "log_scaling_n_floor": 4.0,
            "unpadded_vocab_size": vocab,
            "final_logit_softcapping": 30.0,
            "attn_res_normalize_values": True,
        },
        "mtp_config": {"target_layer_ids": [0]},
    }

    keys = iter(mx.random.split(mx.random.key(seed), 256))

    def rand(shape, scale=0.1, dt=dtype):
        return (mx.random.normal(shape, key=next(keys)) * scale).astype(dt)

    weights = {
        "embed.weight": rand((vocab, d_model), 0.2),
        "embed_norm.weight": mx.ones((d_model,), dtype=dtype),
        "norm.weight": mx.ones((d_model,), dtype=dtype),
        "unembed.weight": rand((vocab, d_model), 0.2),
        "attn_res.output_query": rand((1, d_model), 0.1, mx.float32),
        "middle_cycle_cross_pass_queries": rand((2 * 2, d_model), 0.1, mx.float32),
        "middle_cycle_cross_pass_kv_queries": rand((2 * 2, d_model), 0.1, mx.float32),
    }

    for idx in range(4):
        sliding = idx in config["text_config"]["local_layer_ids"]
        stem = f"layers.{idx}."
        if idx > 0:
            weights[f"attn_res.attn_queries.{idx - 1}"] = rand(
                (1 if sliding else 3, d_model), 0.1, mx.float32
            )
        weights[f"attn_res.mlp_queries.{idx}"] = rand((1, d_model), 0.1, mx.float32)

        if sliding:
            weights[stem + "attn_norm.weight"] = mx.ones((d_model,), dtype=dtype)
        else:
            for k in ("q", "k", "v"):
                weights[stem + f"{k}_input_norm.weight"] = mx.ones((d_model,), dtype=dtype)
        weights[stem + "mlp_norm.weight"] = mx.ones((d_model,), dtype=dtype)

        weights[stem + "attn.wq_du.weight"] = rand((q_heads * head_dim, d_model))
        weights[stem + "attn.wk_dv.weight"] = rand((kv_heads * head_dim, d_model))
        weights[stem + "attn.wv_dv.weight"] = rand((kv_heads * head_dim, d_model))
        weights[stem + "attn.wr_du.weight"] = rand((q_heads * rel_dim, d_model))
        weights[stem + "attn.attn_sink_proj.weight"] = rand((q_heads, d_model))
        weights[stem + "attn.gate_attn.weight"] = rand((q_heads * head_dim, d_model))
        weights[stem + "attn.wo_ud.weight"] = rand((d_model, q_heads * head_dim))
        weights[stem + "attn.q_l2_clip.scale"] = mx.ones((q_heads, head_dim), dtype=dtype)
        weights[stem + "attn.rel_l2_clip.scale"] = mx.ones((q_heads, rel_dim), dtype=dtype)
        weights[stem + "attn.rel_logits_proj.proj"] = rand((rel_dim, extent), 0.15)

        for conv_name in ("k_sconv", "v_sconv"):
            if sliding:
                weights[stem + f"attn.{conv_name}.weight"] = rand(
                    (kv_heads * head_dim, 1, conv_size), 0.1
                )
            else:
                weights[stem + f"attn.{conv_name}.static_w"] = rand(
                    (conv_size, kv_heads * head_dim), 0.1
                )
                weights[stem + f"attn.{conv_name}.weight_proj"] = rand(
                    (kv_heads * conv_size, d_model), 0.1
                )

        weights[stem + "attn_sconv.weight"] = rand((d_model, 1, conv_size), 0.1)
        weights[stem + "mlp_sconv.weight"] = rand((d_model, 1, conv_size), 0.1)

        weights[stem + "mlp.gate.weight"] = rand((n_experts, d_model), 0.1, mx.float32)
        weights[stem + "mlp.gate.bias"] = mx.zeros((n_experts,), dtype=mx.float32)
        weights[stem + "mlp.experts.w13_weight"] = _affine_experts(
            (n_experts, 2 * inter, d_model), next(keys), dtype=dtype
        )
        weights[stem + "mlp.experts.w2_weight"] = _affine_experts(
            (n_experts, d_model, inter), next(keys), dtype=dtype
        )

        if 1 <= idx < 3:
            for ctrl in ("attn", "k", "v", "mlp"):
                weights[stem + f"controllers.{ctrl}.down_weight"] = rand(
                    (ctrl_rank, 2 * d_model), 0.1
                )
                weights[stem + f"controllers.{ctrl}.forget_weight"] = rand(
                    (d_model, ctrl_rank), 0.1
                )
                weights[stem + f"controllers.{ctrl}.gain_weight"] = rand(
                    (d_model, ctrl_rank), 0.1
                )

    model = Model(config, weights, ["mxfp8"] * 4)
    mx.eval(model.parameters())
    return model


def test_temporal_order_kv_matches_window_cache_and_batch_rotating_cache():
    """`temporal_order_kv` yields exact chronological ordering across both
    `WindowCache` (1-arg `_temporal_order(v)`) and `BatchRotatingKVCache`
    (0-arg `_temporal_order()`) before fill, at fill, after wrap, and at exact
    multiples of `max_size`, without mutating `BatchRotatingKVCache`."""
    max_size = 4
    batch = 2
    heads = 2
    dim = 4

    batch_kv = BatchRotatingKVCache(max_size=max_size, left_padding=[0, 0])
    solo_kvs = [WindowCache(max_size=max_size) for _ in range(batch)]

    # Step 1: multi-token prefill (3 tokens < max_size)
    k_pre = mx.arange(batch * heads * 3 * dim, dtype=mx.float32).reshape(batch, heads, 3, dim)
    v_pre = k_pre + 1000.0
    bk, bv = batch_kv.update_and_fetch(k_pre, v_pre)
    bk_ord, bv_ord = temporal_order_kv(batch_kv, bk, bv)
    for b in range(batch):
        sk, sv = solo_kvs[b].update_and_fetch(k_pre[b : b + 1], v_pre[b : b + 1])
        sk_ord, sv_ord = temporal_order_kv(solo_kvs[b], sk, sv)
        assert mx.array_equal(bk_ord[b : b + 1], sk_ord).item()
        assert mx.array_equal(bv_ord[b : b + 1], sv_ord).item()

    # Steps 2..11: decode past max_size, crossing multiple full rotations
    for step in range(3, 13):
        k_tok = mx.full((batch, heads, 1, dim), float(step), dtype=mx.float32) + mx.arange(
            batch, dtype=mx.float32
        )[:, None, None, None] * 100.0
        v_tok = k_tok + 1000.0
        bk, bv = batch_kv.update_and_fetch(k_tok, v_tok)

        idx_before = batch_kv._idx
        rot_before = batch_kv.rotated
        raw_before = mx.array(batch_kv.keys)

        bk_ord, bv_ord = temporal_order_kv(batch_kv, bk, bv)

        # Must not mutate BatchRotatingKVCache in place.
        assert batch_kv._idx == idx_before
        assert batch_kv.rotated == rot_before
        assert mx.array_equal(batch_kv.keys, raw_before).item()

        for b in range(batch):
            sk, sv = solo_kvs[b].update_and_fetch(k_tok[b : b + 1], v_tok[b : b + 1])
            sk_ord, sv_ord = temporal_order_kv(solo_kvs[b], sk, sv)
            assert bk_ord[b : b + 1].shape == sk_ord.shape
            assert mx.array_equal(bk_ord[b : b + 1], sk_ord).item()
            assert mx.array_equal(bv_ord[b : b + 1], sv_ord).item()


def test_temporal_order_kv_slices_partially_filled_batch_rotating_cache():
    """Calling `temporal_order_kv(kv)` with raw `kv.keys` slices off unused
    preallocated slots when `not kv.rotated` (matching `RotatingKVCache`)."""
    kv = BatchRotatingKVCache(max_size=16, left_padding=[0, 0])
    k0 = mx.ones((2, 2, 1, 4), dtype=mx.float32)
    v0 = mx.full((2, 2, 1, 4), 2.0, dtype=mx.float32)
    kv.update_and_fetch(k0, v0)
    assert kv.keys.shape[2] == 16
    assert kv._idx == 1
    assert kv.rotated is False

    ko, vo = temporal_order_kv(kv)
    assert ko.shape == (2, 2, 1, 4)
    assert vo.shape == (2, 2, 1, 4)
    assert mx.array_equal(ko, k0).item()
    assert mx.array_equal(vo, v0).item()


def test_inkling_layer_attention_batch_rotating_cache_matches_window_cache():
    """Direct `Layer.attention` test on a sliding-window layer with
    `BatchRotatingKVCache` vs `WindowCache` across prefill + rotated decode."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        model = _tiny_inkling_model(sliding_window_size=6, dtype=mx.float32, seed=23)
        layer = model.layers[0]
        assert layer.sliding is True

        x_pre = mx.random.normal((2, 5, 64), key=mx.random.key(1))
        batch_kv = BatchRotatingKVCache(max_size=6, left_padding=[0, 0])
        batch_conv = ArraysCache(4)
        solo_kvs = [WindowCache(max_size=6), WindowCache(max_size=6)]
        solo_convs = [ArraysCache(4), ArraysCache(4)]

        out_b = layer.attention(x_pre, x_pre, x_pre, batch_kv, batch_conv, None)
        for i in range(2):
            xi = x_pre[i : i + 1]
            out_s = layer.attention(xi, xi, xi, solo_kvs[i], solo_convs[i], None)
            mx.eval(out_b, out_s)
            assert mx.allclose(out_b[i : i + 1], out_s, atol=1e-5, rtol=1e-5).item()

        # Decode 6 single tokens -> forces BatchRotatingKVCache wrap & rotation
        for step in range(6):
            xt = mx.random.normal((2, 1, 64), key=mx.random.key(10 + step))
            out_b = layer.attention(xt, xt, xt, batch_kv, batch_conv, None)
            for i in range(2):
                xi = xt[i : i + 1]
                out_s = layer.attention(xi, xi, xi, solo_kvs[i], solo_convs[i], None)
                mx.eval(out_b, out_s)
                assert mx.allclose(out_b[i : i + 1], out_s, atol=1e-5, rtol=1e-5).item()
        assert batch_kv.rotated is True
    finally:
        mx.set_default_device(prev)


def _solo_decode(
    model, prompt: list[int], steps: int, *, prefill_step_size: int = 16
) -> tuple[list[int], list[mx.array]]:
    cache = model.make_cache()
    prefix = prompt[:-1]
    for start in range(0, len(prefix), prefill_step_size):
        chunk = prefix[start : start + prefill_step_size]
        model(mx.array([chunk], dtype=mx.int32), cache=cache)
        mx.eval([c.state for c in cache])
    logits = model(mx.array([[prompt[-1]]], dtype=mx.int32), cache=cache)
    mx.eval(logits)
    next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    generated = [next_tok]
    all_logits = [logits[0, -1]]
    for _ in range(steps - 1):
        logits = model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
        mx.eval(logits)
        next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        generated.append(next_tok)
        all_logits.append(logits[0, -1])
    return generated, all_logits


@pytest.mark.parametrize(
    "prompts,prefill_step_size",
    [
        # Single request (issue #715 reproduced even with B=1!)
        ([[1, 5, 9, 13, 17, 21, 25, 29, 33, 37]], 16),
        # Two equal-length concurrent requests
        ([[1, 2, 3, 4, 5, 6, 7, 8, 9], [10, 11, 12, 13, 14, 15, 16, 17, 18]], 16),
        # Two ragged-length concurrent requests + chunked prefill (tests right-padding,
        # conv tail slicing at per-row lengths, finalize rolling, left-padding mask,
        # per-row global log-scaling, and BatchRotatingKVCache rotation!)
        ([[2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26], [3, 7, 11, 15, 19]], 6),
    ],
)
def test_inkling_batch_generator_matches_solo_ar(prompts, prefill_step_size):
    """End-to-end `mlx_lm.generate.BatchGenerator` parity on Inkling 2 Mini.

    Verifies exact token match against solo `WindowCache` + `KVCache` execution
    across single-request, concurrent equal-length, and concurrent ragged +
    chunked-prefill batches, decoding past `sliding_window_size=8`.
    """
    gen_mod = importlib.import_module("mlx_lm.generate")

    model = _tiny_inkling_model(sliding_window_size=8, dtype=mx.float32, seed=41)
    decode_steps = 10

    # Run on a CPU stream so float32 matmul accumulation is width-independent
    # (on Metal GPUs, batched vs solo matmul routes differ by ~5e-4, which can
    # flip top-k random MoE router ties). GPU execution is covered separately.
    with mx.stream(mx.cpu):
        solo_tokens = [
            _solo_decode(model, p, decode_steps, prefill_step_size=prefill_step_size)[0]
            for p in prompts
        ]

    gen = gen_mod.BatchGenerator(
        model,
        stop_tokens=set(),
        sampler=lambda logprobs: mx.argmax(logprobs, axis=-1),
        prefill_step_size=prefill_step_size,
        completion_batch_size=len(prompts),
        prefill_batch_size=len(prompts),
        stream=mx.new_stream(mx.cpu),
    )
    try:
        uids = gen.insert(prompts, max_tokens=[decode_steps] * len(prompts))
        by_uid = {uid: [] for uid in uids}
        while True:
            _, responses = gen.next()
            if not responses and all(len(v) == decode_steps for v in by_uid.values()):
                break
            for r in responses:
                by_uid[r.uid].append(int(r.token))
            if all(len(v) == decode_steps for v in by_uid.values()):
                break

        for idx, uid in enumerate(uids):
            assert by_uid[uid] == solo_tokens[idx], (
                f"batch row {idx} diverged from solo decode: "
                f"batch={by_uid[uid]} vs solo={solo_tokens[idx]}"
            )
    finally:
        gen.close()


def test_inkling_ragged_batched_logits_match_solo_on_cpu():
    """Ragged batched prefill + finalize + multi-step rotated decode on CPU
    produces logits matching solo `WindowCache` + `KVCache` execution to float32
    tolerance (verifies right-pad conv tails, left-pad attention masks, global
    `(B,)` log scaling, and `BatchRotatingKVCache` rotation)."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        model = _tiny_inkling_model(sliding_window_size=6, dtype=mx.float32, seed=73)
        prompts = [
            [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32],
            [4, 9, 14, 19],
        ]
        decode_seq = [
            [7, 13, 19, 25, 31, 37, 43],
            [6, 12, 18, 24, 30, 36, 42],
        ]

        # Solo reference
        solo_caches = [model.make_cache() for _ in prompts]
        for i, p in enumerate(prompts):
            model(mx.array([p], dtype=mx.int32), cache=solo_caches[i])
            mx.eval([c.state for c in solo_caches[i]])

        # Batched merge + ragged chunked prefill + finalize
        fresh = [model.make_cache() for _ in prompts]
        batch_caches = [
            type(entries[0]).merge(list(entries)) for entries in zip(*fresh)
        ]
        lengths = [len(p) for p in prompts]
        width = max(lengths)
        right_pad = [width - n for n in lengths]
        padded = mx.array(
            [p + [0] * pad for p, pad in zip(prompts, right_pad)], dtype=mx.int32
        )
        for c in batch_caches:
            c.prepare(lengths=lengths, right_padding=right_pad)
        for start in range(0, width, 4):
            model(padded[:, start : start + 4], cache=batch_caches)
            mx.eval([c.state for c in batch_caches])
        for c in batch_caches:
            c.finalize()
        mx.eval([c.state for c in batch_caches])

        # Multi-step decode crossing sliding_window_size=6 (triggers rotation!)
        for step in range(len(decode_seq[0])):
            tok_b = mx.array([[decode_seq[0][step]], [decode_seq[1][step]]], dtype=mx.int32)
            logits_b = model(tok_b, cache=batch_caches)
            mx.eval(logits_b)
            for i in range(2):
                logits_s = model(
                    mx.array([[decode_seq[i][step]]], dtype=mx.int32),
                    cache=solo_caches[i],
                )
                mx.eval(logits_s)
                assert mx.allclose(logits_b[i : i + 1], logits_s, atol=1e-4, rtol=1e-4).item()

        sliding_caches = [c for c in batch_caches if isinstance(c, BatchRotatingKVCache)]
        assert sliding_caches and all(c.rotated for c in sliding_caches)
    finally:
        mx.set_default_device(prev)


def test_inkling_batch_generator_runs_on_metal_gpu():
    """Smoke-check `BatchGenerator` on Metal GPU (bfloat16) with two ragged
    concurrent requests decoding past `sliding_window_size`."""
    if not mx.metal.is_available():
        pytest.skip("requires Metal GPU")
    gen_mod = importlib.import_module("mlx_lm.generate")

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        model = _tiny_inkling_model(sliding_window_size=8, dtype=mx.bfloat16, seed=99)
        prompts = [
            [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23],
            [2, 4, 6, 8, 10],
        ]
        gen = gen_mod.BatchGenerator(
            model,
            stop_tokens=set(),
            sampler=lambda logprobs: mx.argmax(logprobs, axis=-1),
            prefill_step_size=8,
            completion_batch_size=2,
            prefill_batch_size=2,
        )
        try:
            uids = gen.insert(prompts, max_tokens=[6, 6])
            by_uid = {uid: [] for uid in uids}
            for _ in range(32):
                _, responses = gen.next()
                for r in responses:
                    by_uid[r.uid].append(int(r.token))
                if all(len(v) == 6 for v in by_uid.values()):
                    break
            assert all(len(v) == 6 for v in by_uid.values())
        finally:
            gen.close()
    finally:
        mx.set_default_device(prev)


def test_fast_round_program_make_ring_accepts_batch_rotating_kv_cache():
    """`fast/round_program._make_ring` uses `temporal_order_kv` and handles a
    rotated `BatchRotatingKVCache` without TypeError."""
    from mtplx.models.inkling.fast.round_program import _make_ring

    kv = BatchRotatingKVCache(max_size=4, left_padding=[0])
    for step in range(6):
        k = mx.full((1, 2, 1, 4), float(step), dtype=mx.float32)
        v = k + 100.0
        kv.update_and_fetch(k, v)
    assert kv.rotated is True
    _make_ring(kv, 4)
    expected = mx.array([2.0, 3.0, 4.0, 5.0], dtype=mx.float32)
    assert mx.array_equal(kv.keys[0, 0, :, 0], expected).item()
    assert mx.array_equal(kv.values[0, 0, :, 0], expected + 100.0).item()


def test_fast_state_make_ring_accepts_batch_rotating_kv_cache():
    """`fast/state.DecodeState._make_ring` uses `temporal_order_kv` and handles
    a rotated `BatchRotatingKVCache` without TypeError."""
    from mtplx.models.inkling.fast.state import DecodeState

    kv = BatchRotatingKVCache(max_size=4, left_padding=[0])
    for step in range(6):
        k = mx.full((1, 2, 1, 4), float(step), dtype=mx.float32)
        v = k + 100.0
        kv.update_and_fetch(k, v)
    assert kv.rotated is True
    dummy = DecodeState.__new__(DecodeState)
    dummy.heads = 2
    dummy.window = 4
    dummy.head_dim = 4
    dummy.dtype = mx.float32
    dummy._make_ring(kv)
    expected = mx.array([2.0, 3.0, 4.0, 5.0], dtype=mx.float32)
    assert mx.array_equal(kv.keys[0, 0, :, 0], expected).item()
    assert mx.array_equal(kv.values[0, 0, :, 0], expected + 100.0).item()
