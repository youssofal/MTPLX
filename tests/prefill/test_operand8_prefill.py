"""The dial's 8-bit operands reach only the projections and widths they are for.

``mtplx.operand8_prefill.install`` swaps the selected 4-bit projections for a
subclass whose prefill-width products run on ``kernels/qmm_operand8.py``. These
tests pin the selection (recurrent and attention projections and the shared
expert; never routers, gates, the head, the draft head or 8-bit layers), that
decode and verify widths and other phases keep the exact 16-bit product, and
that a prefill-width product stays within the lossy bound. Needs an M5-class GPU.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx import operand8_prefill as op8p
from mtplx.attention_context import attention_phase
from mtplx.kernels import qmm_operand8

pytestmark = pytest.mark.skipif(not qmm_operand8.available(), reason="needs tensor units (M5 class)")


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(256, 512, bias=False)
        self.o_proj = nn.Linear(512, 256, bias=False)


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(256, 64, bias=False)  # a router: stays 16-bit
        self.shared_expert_gate = nn.Linear(256, 1, bias=False)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attn()
        self.mlp = _Mlp()


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [_Layer()]
        self.mtp = _Layer()  # the draft head: stays 16-bit
        self.lm_head = nn.Linear(256, 512, bias=False)


def _model():
    mx.random.seed(1)
    model = _Model()
    nn.quantize(model, group_size=64, bits=4)
    model.set_dtype(mx.bfloat16)
    model.eval()
    mx.eval(model.parameters())
    return model


def test_only_the_selected_projections_are_swapped():
    model = _model()
    report = op8p.install(model)
    assert report == {"installed": 2}
    attn = model.layers[0].self_attn
    assert type(attn.q_proj) is op8p.Operand8QuantizedLinear
    assert type(attn.o_proj) is op8p.Operand8QuantizedLinear
    assert type(model.layers[0].mlp.gate) is nn.QuantizedLinear
    assert type(model.mtp.self_attn.q_proj) is nn.QuantizedLinear
    assert type(model.lm_head) is nn.QuantizedLinear


def test_widths_and_phases_outside_prompt_reading_keep_the_exact_product():
    model = _model()
    proj = model.layers[0].self_attn.q_proj
    narrow = (mx.random.normal((1, 8, 256)) * 0.5).astype(mx.bfloat16)
    wide = (mx.random.normal((1, 128, 256)) * 0.5).astype(mx.bfloat16)
    exact_narrow, exact_wide = proj(narrow), proj(wide)
    op8p.install(model)
    with attention_phase("prefill"):
        got_narrow = proj(narrow)
        got_wide = proj(wide)
    with attention_phase("verify"):
        verify_wide = proj(wide)
    mx.eval(exact_narrow, exact_wide, got_narrow, got_wide, verify_wide)
    assert mx.array_equal(got_narrow, exact_narrow).item()
    assert mx.array_equal(verify_wide, exact_wide).item()
    a = np.array(got_wide.astype(mx.float32))
    b = np.array(exact_wide.astype(mx.float32))
    rel = float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b**2)))
    assert 0 < rel < 2e-2  # lossy, and close
