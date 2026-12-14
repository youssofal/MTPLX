"""Launch cut ``moe_draft_row``: the draft head's expert block with joined gate and up packs, at one row.

Two things are tested here without the real pack: the load-time join of the
head's gate and up packs (``attach_mtp`` on a sidecar written in the pack's
layout, with fewer experts so the file stays small), and the rules that send
a call of the head's layer to the one-row lane or leave it on the stock
chain.  The lane's bits on the real geometry are proven on the head's own
packs when the layer is bound (``moe_rows.install_draft_layer``).
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from mtplx.attention_context import attention_phase
from mtplx.commands.forge_qwen4_exp import mtp_module_rule
from mtplx.kernels import launch_cuts, moe_rows
from mtplx.models import qwen4_exp

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")

EXPERTS = 16
ROPE = {
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "partial_rotary_factor": 0.25,
    "rope_theta": 10_000_000,
    "rope_type": "default",
}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(launch_cuts.ENV, raising=False)
    launch_cuts.reset_for_tests()
    moe_rows.reset_state()
    yield
    launch_cuts.reset_for_tests()
    moe_rows.reset_state()


def _declines() -> int:
    return sum(launch_cuts.report()[moe_rows.DRAFT_CUT]["declined"].values())


def _args():
    return qwen4_exp.TextArgs(
        num_hidden_layers=4,
        vocab_size=512,
        num_experts=EXPERTS,
        eos_token_id=1,
        rope_parameters=dict(ROPE),
    )


@pytest.fixture(scope="module")
def sidecar(tmp_path_factory):
    """A draft sidecar in the pack's layout: 4-bit group 32 experts and attention
    projections, 8-bit group 64 router and shared expert, bfloat16 elsewhere."""

    folder = tmp_path_factory.mktemp("draft-sidecar")
    mx.random.seed(41)
    head = qwen4_exp.Qwen4ExpMTP(_args())

    def rule(path, module):
        if not hasattr(module, "to_quantized"):
            return False
        decided = mtp_module_rule(path + ".weight", mtp_bits=4, mtp_group=32, qsa_8bit=False)
        return {"bits": int(decided[0]), "group_size": int(decided[1])} if decided is not None else False

    nn.quantize(head, group_size=64, bits=8, class_predicate=rule)
    arrays = {}
    for key, value in tree_flatten(head.parameters()):
        if mx.issubdtype(value.dtype, mx.floating):
            value = value.astype(mx.bfloat16)
        arrays["mtp." + key] = value
    mx.eval(arrays)
    mx.save_safetensors(str(folder / "mtp.safetensors"), arrays)
    return folder


def _attach(folder, monkeypatch, joined: bool):
    monkeypatch.setenv("MTPLX_FUSED_GATE_UP", "1" if joined else "0")
    holder = SimpleNamespace(language_model=SimpleNamespace(args=_args()))
    assert qwen4_exp.Model.attach_mtp(holder, folder) is True
    return holder.language_model.mtp


def _draft_inputs(seed: int):
    keys = mx.random.split(mx.random.key(seed), 2)
    widened = mx.random.normal((1, 1, 4 * 2560), key=keys[0]).astype(mx.bfloat16)
    token = (mx.random.normal((1, 1, 2560), key=keys[1]) * 0.05).astype(mx.bfloat16)
    return widened, token


def test_the_sidecar_has_the_packs_layout(sidecar):
    raw = mx.load(str(sidecar / "mtp.safetensors"))
    gate = raw["mtp.layers.0.mlp.switch_mlp.gate_proj.weight"]
    assert gate.dtype == mx.uint32 and tuple(gate.shape) == (EXPERTS, 640, 320)
    assert tuple(raw["mtp.layers.0.mlp.switch_mlp.gate_proj.scales"].shape) == (EXPERTS, 640, 80)
    assert tuple(raw["mtp.layers.0.mlp.shared_expert.up_proj.weight"].shape) == (640, 640)
    assert tuple(raw["mtp.layers.0.mlp.shared_expert.up_proj.scales"].shape) == (640, 40)


def test_attach_joins_gate_and_up_row_for_row(sidecar, monkeypatch):
    split = _attach(sidecar, monkeypatch, joined=False)
    joined = _attach(sidecar, monkeypatch, joined=True)
    block, stock = joined.layers[0].mlp, split.layers[0].mlp
    assert type(block.switch_mlp) is qwen4_exp._FusedGateUpSwitchGLU
    assert type(block.shared_expert) is qwen4_exp._FusedGateUpMLP
    assert type(stock.switch_mlp) is not qwen4_exp._FusedGateUpSwitchGLU
    assert (block.switch_mlp.bits, block.switch_mlp.group_size) == (4, 32)
    assert (block.shared_expert.bits, block.shared_expert.group_size) == (8, 64)

    keys = {key for key, _ in tree_flatten(joined.parameters())}
    assert "layers.0.mlp.switch_mlp.gu_weight" in keys and "layers.0.mlp.shared_expert.gu_biases" in keys
    assert not any(".gate_proj." in key or ".up_proj." in key for key in keys if ".mlp." in key)

    for name, part in (("gu_weight", "weight"), ("gu_scales", "scales"), ("gu_biases", "biases")):
        routed = getattr(block.switch_mlp, name)
        assert routed.shape[1] == 2 * 640
        assert mx.array_equal(routed[:, :640], getattr(stock.switch_mlp.gate_proj, part)).item()
        assert mx.array_equal(routed[:, 640:], getattr(stock.switch_mlp.up_proj, part)).item()
        shared = getattr(block.shared_expert, name)
        assert shared.shape[0] == 2 * 640
        assert mx.array_equal(shared[:640], getattr(stock.shared_expert.gate_proj, part)).item()
        assert mx.array_equal(shared[640:], getattr(stock.shared_expert.up_proj, part)).item()
    # every other tensor is the one the split head loaded
    other = dict(tree_flatten(split.parameters()))
    for key, value in tree_flatten(joined.parameters()):
        if ".gu_" not in key:
            assert mx.array_equal(value, other[key]).item(), key


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_a_draft_step_has_the_same_bits_with_joined_packs(sidecar, monkeypatch, seed):
    # Isolate stock split SwitchGLU vs joined _FusedGateUpSwitchGLU bit-exactness:
    # default-on MTPLX_V3_MOE_PANEL=1 routes only unfused SwitchGLU to the Class-C
    # v3_affine_panel kernel while _FusedGateUpSwitchGLU stays on Class-A gather_qmm.
    monkeypatch.setenv("MTPLX_V3_MOE_PANEL", "0")
    split = _attach(sidecar, monkeypatch, joined=False)
    joined = _attach(sidecar, monkeypatch, joined=True)
    widened, token = _draft_inputs(seed)
    with attention_phase("unknown"):
        want = split(widened, token, [qwen4_exp.QSACache(4)])
        got = joined(widened, token, [qwen4_exp.QSACache(4)])
        mx.eval(want, got)
    assert want.dtype == got.dtype and tuple(want.shape) == tuple(got.shape)
    assert launch_cuts.bits_equal(want, got)


def test_the_cuts_rollback_loads_the_head_as_it_always_was(sidecar, monkeypatch):
    monkeypatch.setenv(launch_cuts.ENV, f"a,-{moe_rows.DRAFT_CUT}")
    launch_cuts.reset_for_tests()
    rolled_back = _attach(sidecar, monkeypatch, joined=True)  # the join switch alone is not enough
    monkeypatch.delenv(launch_cuts.ENV)
    launch_cuts.reset_for_tests()
    split = _attach(sidecar, monkeypatch, joined=False)
    assert type(rolled_back.layers[0].mlp.switch_mlp) is type(split.layers[0].mlp.switch_mlp)
    assert type(rolled_back.layers[0].mlp.shared_expert) is type(split.layers[0].mlp.shared_expert)
    left, right = dict(tree_flatten(rolled_back.parameters())), dict(tree_flatten(split.parameters()))
    assert set(left) == set(right)
    assert all(mx.array_equal(left[key], right[key]).item() for key in left)


def test_without_the_join_switch_the_head_keeps_its_split_packs(monkeypatch):
    monkeypatch.setenv("MTPLX_FUSED_GATE_UP", "0")
    block = SimpleNamespace(switch_mlp=object(), shared_expert=object())
    weights = {"layers.0.mlp.switch_mlp.gate_proj.weight": mx.zeros((2, 4, 320), dtype=mx.uint32)}
    before = dict(weights)
    assert qwen4_exp._fuse_mtp_gate_up(SimpleNamespace(layers=[SimpleNamespace(mlp=block)]), weights) == 0
    assert weights == before


def test_a_head_that_is_not_packed_keeps_its_split_modules(monkeypatch):
    monkeypatch.setenv("MTPLX_FUSED_GATE_UP", "1")
    switch, shared = object(), object()
    block = SimpleNamespace(switch_mlp=switch, shared_expert=shared)
    weights = {
        "layers.0.mlp.switch_mlp.gate_proj.weight": mx.zeros((2, 4, 2560), dtype=mx.bfloat16),
        "layers.0.mlp.switch_mlp.up_proj.weight": mx.zeros((2, 4, 2560), dtype=mx.bfloat16),
    }
    assert qwen4_exp._fuse_mtp_gate_up(SimpleNamespace(layers=[SimpleNamespace(mlp=block)]), weights) == 0
    assert block.switch_mlp is switch and block.shared_expert is shared
    assert set(weights) == {
        "layers.0.mlp.switch_mlp.gate_proj.weight",
        "layers.0.mlp.switch_mlp.up_proj.weight",
    }


def test_the_cut_is_on_by_default_and_follows_the_one_row_form(monkeypatch):
    assert moe_rows.DRAFT_CUT in launch_cuts.DEFAULT_ON
    assert launch_cuts.requested(moe_rows.DRAFT_CUT)
    assert launch_cuts.serves(moe_rows.DRAFT_CUT) == launch_cuts.serves(moe_rows.JOINED_CUT)
    monkeypatch.setenv(launch_cuts.ENV, f"a,-{moe_rows.DRAFT_CUT}")
    launch_cuts.reset_for_tests()
    assert not launch_cuts.requested(moe_rows.DRAFT_CUT)
    assert not launch_cuts.serves(moe_rows.DRAFT_CUT)


def test_no_head_and_an_unserved_trunk_leave_the_stock_layer():
    assert moe_rows.install_draft_layer(None) == {
        "cut": moe_rows.DRAFT_CUT,
        "bound": False,
        "reason": "no draft head layer",
    }
    layer = SimpleNamespace(mlp=None)
    report = moe_rows.install_draft_layer(layer)
    assert report["bound"] is False
    assert getattr(layer, moe_rows._DRAFT_ATTR) is None
    assert moe_rows.draft_form(layer, 1, mx.bfloat16) is None
    assert _declines() == 1


def test_a_head_the_lane_was_not_written_for_keeps_the_stock_layer(sidecar, monkeypatch):
    from mtplx import qwen4_m4_stage3 as stage3

    head = _attach(sidecar, monkeypatch, joined=True)  # 16 experts: not the routing kernels' geometry
    monkeypatch.setitem(moe_rows._SERVED, (1, launch_cuts.EAGER_PLAIN), "joined")
    report = stage3.install_draft_row_layer(SimpleNamespace(mtp=head))
    assert report["bound"] is False and report["reason"]
    assert type(head.layers[0]) is qwen4_exp.DecoderLayer
    assert stage3.install_draft_row_layer(SimpleNamespace())["reason"] == "no draft head layer"


def test_only_a_one_row_draft_step_takes_the_lane(monkeypatch):
    layer = SimpleNamespace()
    setattr(layer, moe_rows._DRAFT_ATTR, "joined")
    with attention_phase("unknown"):
        assert moe_rows.draft_form(layer, 1, mx.bfloat16) == "joined"
        assert moe_rows.draft_form(layer, 2, mx.bfloat16) is None
        assert moe_rows.draft_form(layer, 1, mx.float16) == "joined"
        assert moe_rows.draft_form(layer, 1, mx.float32) is None
        assert moe_rows.draft_form(SimpleNamespace(), 1, mx.bfloat16) is None
    assert _declines() == 0
    for phase in ("prefill", "decode_verify"):
        with attention_phase(phase):
            assert moe_rows.draft_form(layer, 1, mx.bfloat16) is None
    assert _declines() == 2
    monkeypatch.setenv(launch_cuts.ENV, f"a,-{moe_rows.DRAFT_CUT}")
    launch_cuts.reset_for_tests()
    with attention_phase("unknown"):
        assert moe_rows.draft_form(layer, 1, mx.bfloat16) is None


def test_an_operators_own_expert_lane_keeps_its_calls(monkeypatch):
    layer = SimpleNamespace()
    setattr(layer, moe_rows._DRAFT_ATTR, "joined")
    monkeypatch.setattr(qwen4_exp, "_fused_moe_decode_enabled", lambda: True)
    with attention_phase("unknown"):
        assert moe_rows.draft_form(layer, 1, mx.bfloat16) is None
