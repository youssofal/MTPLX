"""CPU admission checks for the sampled dense executor."""

from collections import Counter
from types import SimpleNamespace

from mtplx.engine.dense_decode import DenseDecode, default_decline, qualified_default
from mtplx.round_program import SWITCH, RoundLane, enabled


def test_dense_round_default_is_bound_to_measured_pack_device_and_overrides(monkeypatch):
    def matrix(bits):
        return dict(bits=bits, group_size=64, mode="affine")

    quant = matrix(5)
    quant["language_model.model.embed_tokens"] = matrix(6)
    for n in range(32):
        names = (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")) if n % 4 == 3 else
                 ("linear_attn", ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")))
        for name in names[1]:
            quant[f"language_model.model.layers.{n}.{names[0]}.{name}"] = matrix(8)
    text = dict(hidden_size=2560, intermediate_size=9216, dtype="bfloat16")
    pack = dict(model_type="qwen3_5", text_config=text, quantization=quant,
                tie_word_embeddings=True, mtplx_mtp_quantization=matrix(4))
    proofs = SimpleNamespace(identity=dict(device="Apple M5 Max", mlx="0.32.2"))
    monkeypatch.delenv(SWITCH, raising=False)
    assert not enabled()
    assert enabled(default=qualified_default(pack, proofs))
    quant["bits"] = 6
    assert qualified_default(pack, proofs)
    assert not qualified_default(pack, None)
    assert not qualified_default(pack, SimpleNamespace(identity=dict(proofs.identity, device="Apple M4")))
    assert not qualified_default(pack, SimpleNamespace(identity=dict(proofs.identity, mlx="0.32.3")))
    assert not qualified_default(dict(pack, text_config=dict(text, dtype="float16")), proofs)
    assert not qualified_default(dict(pack, text_config=dict(text, hidden_size=4096)), proofs)
    assert not qualified_default(dict(pack, model_type="qwen3_5_moe"), proofs)
    projection = "language_model.model.layers.0.linear_attn.in_proj_z"
    misplaced = "language_model.model.layers.0.mlp.gate_proj"
    quant[misplaced] = quant.pop(projection)
    assert not qualified_default(pack, proofs)
    quant[projection] = quant.pop(misplaced)
    quant[projection] = matrix(6)
    assert not qualified_default(pack, proofs)
    monkeypatch.setenv(SWITCH, "0")
    assert not enabled(default=True)
    monkeypatch.setenv(SWITCH, "1")
    assert enabled()


def test_dense_default_requires_matching_step_read_and_preserves_client_sampler():
    from mtplx.sampling import SamplerConfig

    sampler = SamplerConfig()
    plan = SimpleNamespace(rows=65536)
    bank = SimpleNamespace(_generic_read_plan=(20, 0.6, True))
    backend = "linear_gdn_from_conv_tape"
    assert default_decline(sampler, plan, "installed", backend, bank) is None
    assert default_decline(SamplerConfig(top_p=1.0), plan, "installed", backend, bank) == "target_sampler"
    assert default_decline(sampler, None, "declined:no_frspec_head", backend, bank) == (
        "sampled_chain:declined:no_frspec_head"
    )
    for read in (None, (20, 1.0, True), (20, 0.6, False)):
        bank._generic_read_plan = read
        assert default_decline(sampler, plan, "installed", backend, bank) == "verify_step_read"


def test_dense_executor_preserves_engine_shutdown_and_requires_a_confirmed_read(monkeypatch):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")
    loop, reason = DenseDecode.open(None, None, None, None, None, policy=None,
                                    prompt=[], stops=set(), tokens=[], single=False, streaming=True)
    assert loop is None and reason == "dense executor unavailable"

    loop = DenseDecode(None, None, None, [], False, True)
    run = loop.runner([], 7, False, 12, 3, [])
    assert run(None, None, [], 0) == (None, "dense_read_unconfirmed", 0, None)
    assert loop.report()["committed_rounds"] == loop.report()["executed_rounds"] == 0


def test_dense_draft_reserve_matches_cold_and_restored_prefixes(monkeypatch):
    import mlx.core as mx
    from mtplx import round_program

    budget = 3 * 1024 * 2 * 2 * mx.float32.size
    monkeypatch.setattr(round_program, "_room", lambda need: need <= budget)
    with mx.stream(mx.cpu):
        # Initial prompt, exact restore, trimmed prefix plus edit, edit restore.
        for size, used in ((1024, 825), (825, 825), (1081, 1005), (2201, 1005), (1005, 1005)):
            rows = mx.arange(size * 4, dtype=mx.float32).reshape(1, 2, size, 2)
            entry = SimpleNamespace(keys=rows, values=-rows, offset=used)
            assert round_program._reserve_draft_history(entry, used + 4, dense=True)
            assert entry.keys.shape == entry.values.shape == (1, 2, 1024, 2)
            assert entry.offset == used
            assert mx.array_equal(entry.keys[:, :, :used], rows[:, :, :used]).item()
            assert mx.array_equal(entry.values[:, :, :used], -rows[:, :, :used]).item()
            if size == 1024:
                assert entry.keys is rows

        before = entry.keys
        assert not round_program._reserve_draft_history(entry, 1028, dense=True)
        assert entry.keys is before


def test_dense_draft_growth_and_restore_share_a_replay_capacity(monkeypatch):
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache
    from mtplx import round_program

    monkeypatch.setattr(round_program, "_room", lambda need: True)
    with mx.stream(mx.cpu):
        cold, restored = KVCache(), KVCache()
        rows = mx.arange(1025, dtype=mx.float32).reshape(1, 1, -1, 1)
        for chunk in (rows[:, :, :1024], rows[:, :, 1024:]):
            cold.update_and_fetch(chunk, -chunk)
        restored.state = cold.state
        assert cold.keys.shape[2] == 1280 and restored.keys.shape[2] == 1025
        for entry in (cold, restored):
            assert round_program._reserve_draft_history(entry, entry.offset + 4, dense=True)
            assert entry.offset == 1025 and entry.keys.shape[2] == entry.values.shape[2] == 2048
            assert mx.array_equal(entry.state[0], rows).item()
            assert mx.array_equal(entry.state[1], -rows).item()


def test_late_read_refusal_precedes_state_binding(monkeypatch):
    from mtplx import fast_sampling
    from mtplx.sampling import SamplerConfig

    lane = SimpleNamespace(sampled=True, depth=3, dense_loop=object(), reasons=Counter(),
                           sampler=SamplerConfig(), read_plan=(20, 0.6, True))
    monkeypatch.setitem(fast_sampling._STEP_READ, "verdict", "first read differed")
    assert RoundLane.round(lane, None, None, None, 1, committed_count=1, stop=None, exact=False) is None
    assert lane.reasons == {"verify read disabled": 1}


def test_guarded_tied_draft_uses_full_logits_and_image_offset(monkeypatch):
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx_lm.models.cache import KVCache

    from mtplx import compact_vocab_guard, draft_program, round_program
    from mtplx.dense_mrope import DenseMRopeAdapter, DenseMRopeState, dense_mrope_scope
    from mtplx.draft_lm_head import _make_embedding_as_linear_head
    from mtplx.kernels import draft_step

    with mx.stream(mx.cpu):
        tied = nn.QuantizedEmbedding(96, 64, bits=6, group_size=64)
        saved, _ = _make_embedding_as_linear_head(tied, bits=6, group_size=64, mode="affine")
        compact = object()
        attention = SimpleNamespace(rope=DenseMRopeAdapter(None, (0, 1, 2), "mtp"), num_attention_heads=1)
        text = SimpleNamespace(model=SimpleNamespace(embed_tokens=tied),
                               mtp=SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)]),
                               mtp_forward=lambda h, *a, **kw: (saved(h), h),
                               _mtplx_draft_lm_head=compact, _mtplx_frspec_draft_head=compact,
                               _mtplx_frspec_saved_head=saved)
        rt = SimpleNamespace(dense_round_default=True, mtp_adapter_path=None)
        proofs = SimpleNamespace(decide=lambda *a: (True, None))
        step = draft_step.Step(text, (mx.bfloat16, 64, 1, 8), proofs)
        cache = KVCache()
        cache.keys, cache.values = [mx.zeros((1, 1, 16, 8), mx.bfloat16) for _ in range(2)]
        cache.offset = 9
        hidden = mx.ones((1, 1, 64), mx.bfloat16)
        args = (rt, hidden, mx.array([[1]]), [cache], "embedding_hidden", "post_norm", None)
        # Stand in for Metal attention and replay. Keep the actual comparison
        # with the saved projection, including its second probe.
        def body(text, h, token, k, v, offset, rotary, *, project, **kwargs):
            assert rotary.item() == offset.item() - 3
            return project(h), h, k, v, h

        monkeypatch.setattr(draft_step, "program", body)
        monkeypatch.setattr(draft_program, "draft_site", lambda _: SimpleNamespace(plan=lambda *a, **k: False))
        guard = compact_vocab_guard.Guard(np.arange(96) < 32, window=4, enter=.5, exit=0, min_observed=4)
        try:
            with dense_mrope_scope(DenseMRopeState(np.zeros((3, 5)), delta=-3)):
                assert step.run(*args, dense_full=True) is None
                guard.observe([80] * 4)
                result = step.run(*args, dense_full=True)
                assert result is not None and mx.array_equal(result[0], saved(hidden)).item()
                assert cache.offset == 10
                restored = KVCache()
                restored.state = cache.state
                warm = (*args[:3], [restored], *args[4:])
                monkeypatch.setattr(round_program, "_room", lambda need: False)
                assert step.run(*warm, dense_full=True) is None
                assert restored.offset == restored.keys.shape[2] == 10
                monkeypatch.setattr(round_program, "_room", lambda need: True)
                result = step.run(*warm, dense_full=True)
                assert result is not None and mx.array_equal(result[0], saved(hidden)).item()
                assert restored.offset == 11 and restored.keys.shape[2] == cache.keys.shape[2] == 1024
                guard.observe([80] * 4 + [1] * 4)
                assert step.run(*args, dense_full=True) is None and cache.offset == 10
                guard.observe([80] * 4 + [1] * 4 + [80] * 4)
                text.mtp_forward = lambda h, *a, **kw: (saved(h) + 1, h)
                assert step.run(*args[:-2], "pre_norm", None, dense_full=True) is None
                assert "eager draft output" in next(reversed(step.plans.values()))[2]
                assert cache.offset == 10
        finally:
            guard.close()
