"""Each shipped pack outside the dense lane keeps its compiled-verify verdict (review S10).

``_compiled_verify_pack_refusal`` judges the widths of every layer's covered
projections, not layer 0's MLP alone. The widths below were read from each
shipped pack's ``config.json`` on 20 Nov 2026 (base bits and every per-module
override, over all 64 layers), so a pack rebuilt with a 5- or 6-bit override
shows up here instead of silently verifying eager.
"""

from types import SimpleNamespace

import pytest

from mtplx import graphbank
from mtplx.engine import sites_qwen35

# pack -> {(owner, projection): widths across its layers}
SHIPPED = {
    "Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed": {
        ("mlp", "gate_proj"): (4, 8), ("self_attn", "q_proj"): (4,), ("linear_attn", "in_proj_qkvz"): (4,),
    },
    "Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed-V2": {
        ("mlp", "gate_proj"): (4, 8), ("self_attn", "q_proj"): (4,), ("linear_attn", "in_proj_qkvz"): (4,),
    },
    # Prism ternary trunks: admitted only with the loader's own float16 report.
    "Bonsai-3.8-27B-MTPLX-Optimized-Speed": {
        ("mlp", "gate_proj"): (2,), ("self_attn", "q_proj"): (2,), ("linear_attn", "in_proj_qkvz"): (2,),
    },
    "Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed": {
        ("mlp", "gate_proj"): (2,), ("self_attn", "q_proj"): (2,), ("linear_attn", "in_proj_qkvz"): (2,),
    },
}
PRISM = {"Bonsai-3.8-27B-MTPLX-Optimized-Speed", "Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed"}


def _runtime(widths):
    """One stub layer per (projection, width) pair, the way the policy walks a loaded trunk."""

    layers = []
    for (owner, name), values in widths.items():
        for bits in values:
            layers.append(SimpleNamespace(**{owner: SimpleNamespace(**{name: SimpleNamespace(bits=bits)})}))
    model = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=layers)))
    return SimpleNamespace(model=model, dense_verify_default=False)


@pytest.fixture()
def outside_the_dense_lane(monkeypatch):
    monkeypatch.delenv("MTPLX_COMPILED_VERIFY_FORCE", raising=False)
    monkeypatch.setattr(sites_qwen35, "serves", lambda runtime: False)
    return monkeypatch


@pytest.mark.parametrize("pack", sorted(SHIPPED))
def test_every_shipped_pack_keeps_its_verdict(pack, outside_the_dense_lane):
    runtime = _runtime(SHIPPED[pack])
    outside_the_dense_lane.setattr(graphbank, "_prism_ternary_fp16_loaded", lambda rt: pack in PRISM)
    assert graphbank._compiled_verify_pack_refusal(runtime) is None
    if pack in PRISM:
        # Without the loader's float16 report a 2-bit trunk is not admitted.
        outside_the_dense_lane.setattr(graphbank, "_prism_ternary_fp16_loaded", lambda rt: False)
        assert graphbank._compiled_verify_pack_refusal(runtime) == "quant_bits_gate:bits=2"


def test_a_six_bit_override_on_a_27b_trunk_is_refused_by_name(outside_the_dense_lane):
    outside_the_dense_lane.setattr(graphbank, "_prism_ternary_fp16_loaded", lambda rt: False)
    widths = dict(SHIPPED["Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed"])
    widths[("mlp", "gate_proj")] = (4, 6, 8)
    assert graphbank._compiled_verify_pack_refusal(_runtime(widths)) == "quant_bits_gate:bits=(4, 6, 8)"
