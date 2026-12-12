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


def test_late_read_refusal_precedes_state_binding(monkeypatch):
    from mtplx import fast_sampling
    from mtplx.sampling import SamplerConfig

    lane = SimpleNamespace(sampled=True, depth=3, dense_loop=object(), reasons=Counter(),
                           sampler=SamplerConfig(), read_plan=(20, 0.6, True))
    monkeypatch.setitem(fast_sampling._STEP_READ, "verdict", "first read differed")
    assert RoundLane.round(lane, None, None, None, 1, committed_count=1, stop=None, exact=False) is None
    assert lane.reasons == {"verify read disabled": 1}
