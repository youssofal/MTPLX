"""A Qwen4 expert model loads with the weights it was published with, where nobody quantized a layer."""

from __future__ import annotations

import json
from dataclasses import asdict
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_map

from mtplx import runtime
from mtplx.kernels import qwen4_qproduct
from mtplx.models.qwen4_exp import Model, ModelArgs, TextArgs

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="the load checks Metal kernels")

TEXT = asdict(TextArgs(
    hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=32, vocab_size=128,
    layer_types=["linear_attention", "full_attention"], linear_num_value_heads=4, linear_num_key_heads=2,
    linear_key_head_dim=32, linear_value_head_dim=16, linear_conv_kernel_dim=4, num_experts=4, num_experts_per_tok=2,
    moe_intermediate_size=64, shared_expert_intermediate_size=64, hc_count=2, hc_lowrank=16, indexer_n_heads=2,
    indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=8, indexer_compress_ratio=4, ple_layer_ids=[],
    partial_rotary_factor=0.25, eos_token_id=0,
))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("quantized", ["nothing", "everything but the router", "everything"])
def test_it_loads_and_the_group_kernels_know_its_number_type(quantized, dtype, monkeypatch, tmp_path):
    mx.random.seed(0)
    model = Model(ModelArgs(model_type="qwen4_exp", text_config=TEXT))
    model.update(tree_map(lambda p: p.astype(dtype) if p.dtype == mx.float32 else p, model.parameters()))
    if quantized != "nothing":
        nn.quantize(model, group_size=32, bits=8, class_predicate=lambda path, layer: (
            hasattr(layer, "to_quantized") and layer.weight.shape[-1] % 32 == 0
            and (quantized == "everything" or not path.endswith("mlp.gate"))
        ))
    mx.eval(model.parameters())
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "text_config": TEXT}))
    monkeypatch.setattr(runtime, "_load_base_model", lambda path, config: (model, SimpleNamespace(eos_token_id=0)))
    monkeypatch.setenv("MTPLX_QWEN4_QPRODUCT", "1")  # as every Qwen4 start sets it
    asked = []
    monkeypatch.setattr(qwen4_qproduct, "install_exact_kernels", lambda dtype, proofs, *, scored: asked.append(dtype) or {})

    loaded = runtime.load(tmp_path, mtp=False)

    assert loaded.model is model and asked == [dtype]
