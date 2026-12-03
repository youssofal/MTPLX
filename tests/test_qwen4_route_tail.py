"""CPU-only unit tests for standalone Qwen4 fixed-M4 routing-tail fusion (PR #660).

Verifies kernel source specialization (`#define ROUTE_TAIL_ONLY`), contract
validation across FP16/BF16/invalid configs, `_verify_route` dispatch gating,
env kill-switches, and safe fallback without executing Metal GPU kernels.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.compile_state import compiled_step_body
from mtplx.kernels import qwen4_m4_route as route_kernel
from mtplx.models.qwen4_exp import SparseMoeBlock


def _fake_block(
    *,
    num_experts: int = 512,
    top_k: int = 10,
    norm_topk_prob: bool = True,
    scale_dtype=mx.float16,
    quantized: bool = True,
):
    if quantized:
        gate = SimpleNamespace(scales=mx.zeros((num_experts, 40), dtype=scale_dtype))
    else:
        gate = SimpleNamespace(weight=mx.zeros((num_experts, 2560), dtype=scale_dtype))
    return SimpleNamespace(
        num_experts=num_experts,
        top_k=top_k,
        norm_topk_prob=norm_topk_prob,
        gate=gate,
    )


def test_tail_only_source_defines_route_tail_only_and_specializes_dtype():
    bf_header, bf_source = route_kernel.tail_only_source(mx.bfloat16)
    assert bf_header.startswith("#define ROUTE_TAIL_ONLY\n")
    assert "#ifndef ROUTE_TAIL_ONLY" in bf_source
    assert "bfloat picked[TTOPK];" in bf_source
    assert "half picked[TTOPK];" not in bf_source

    fp_header, fp_source = route_kernel.tail_only_source(mx.float16)
    assert fp_header.startswith("#define ROUTE_TAIL_ONLY\n")
    assert "#ifndef ROUTE_TAIL_ONLY" in fp_source
    assert "half picked[TTOPK];" in fp_source
    assert "bfloat picked[TTOPK];" not in fp_source


def test_check_tail_contract_accepts_fp16_and_bf16_and_rejects_mismatches():
    assert route_kernel.check_tail_contract(_fake_block(scale_dtype=mx.float16), index=0) == mx.float16
    assert route_kernel.check_tail_contract(_fake_block(scale_dtype=mx.bfloat16), index=0) == mx.bfloat16
    assert route_kernel.check_tail_contract(
        _fake_block(scale_dtype=mx.float16, quantized=False), index=0
    ) == mx.float16

    assert route_kernel.check_tail_contract(
        _fake_block(num_experts=256, top_k=8, scale_dtype=mx.bfloat16), index=0
    ) == mx.bfloat16

    with pytest.raises(ValueError, match="unsupported routing geometry"):
        route_kernel.check_tail_contract(_fake_block(num_experts=64), index=0)
    with pytest.raises(ValueError, match="unsupported routing geometry"):
        route_kernel.check_tail_contract(_fake_block(top_k=0), index=0)
    with pytest.raises(ValueError, match="top-k probability normalization"):
        route_kernel.check_tail_contract(_fake_block(norm_topk_prob=False), index=0)
    with pytest.raises(ValueError, match="stream dtype"):
        route_kernel.check_tail_contract(_fake_block(scale_dtype=mx.float32), index=0)
    with pytest.raises(ValueError, match="stream dtype"):
        route_kernel.check_tail_contract(
            _fake_block(scale_dtype=mx.bfloat16), index=0, allowed_dtypes=(mx.float16,)
        )


def test_verify_route_dispatches_tail_only_inside_compiled_m4_16bit():
    class _StubMoe:
        top_k = 10
        norm_topk_prob = True
        _verify_route = SparseMoeBlock._verify_route

        def __init__(self, dtype):
            self._dtype = dtype

        def gate(self, x):
            batch, seq, _ = x.shape
            with mx.stream(mx.cpu):
                return mx.arange(batch * seq * 16, dtype=self._dtype).reshape(batch, seq, 16)

    calls: list[tuple[int, ...]] = []

    def fake_tail(logits):
        calls.append(tuple(logits.shape))
        with mx.stream(mx.cpu):
            return (
                mx.zeros((4, 10), dtype=mx.uint32),
                mx.full((4, 10), 0.1, dtype=logits.dtype),
            )

    with mx.stream(mx.cpu):
        for dtype in (mx.float16, mx.bfloat16):
            stub = _StubMoe(dtype)
            x4 = mx.zeros((1, 4, 8), dtype=dtype)
            x3 = mx.zeros((1, 3, 8), dtype=dtype)

            # Outside compiled_step_body: stays on stock path.
            calls.clear()
            inds, scores = stub._verify_route(x4, fake_tail)
            assert calls == []
            assert tuple(inds.shape) == (1, 4, 10)
            assert tuple(scores.shape) == (1, 4, 10)

            # Inside compiled_step_body with M=4 and 16-bit logits: dispatches tail.
            with compiled_step_body():
                inds, scores = stub._verify_route(x4, fake_tail)
            assert calls == [(4, 16)]
            assert tuple(inds.shape) == (1, 4, 10)
            assert scores.dtype == dtype

            # Wrong row count (M=3) inside compiled_step_body: stays on stock path.
            calls.clear()
            with compiled_step_body():
                inds3, scores3 = stub._verify_route(x3, fake_tail)
            assert calls == []
            assert tuple(inds3.shape) == (1, 3, 10)
            assert tuple(scores3.shape) == (1, 3, 10)

        # FP32 logits stay on stock path even inside compiled_step_body with M=4.
        stub_f32 = _StubMoe(mx.float32)
        calls.clear()
        with compiled_step_body():
            stub_f32._verify_route(mx.zeros((1, 4, 8), dtype=mx.float32), fake_tail)
        assert calls == []


def test_install_route_tail_declines_cleanly_without_gpu_or_on_contract_mismatch(monkeypatch):
    # 1) No Metal available -> safe decline without touching GPU.
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    inner = SimpleNamespace(layers=[SimpleNamespace(mlp=_fake_block())], args=SimpleNamespace(hidden_size=2560))
    res = route_kernel.install_route_tail(inner)
    assert res == {"installed": False, "reason": "no_metal"}

    # 2) Contract mismatch (e.g. tiny synthetic model with 16 experts) -> safe decline.
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    bad_block = _fake_block(num_experts=16)
    bad_block._verify_route = lambda *a, **kw: None
    bad_inner = SimpleNamespace(layers=[SimpleNamespace(mlp=bad_block)], args=SimpleNamespace(hidden_size=64))
    res2 = route_kernel.install_route_tail(bad_inner)
    assert res2["installed"] is False
    assert res2["reason"].startswith("contract_mismatch:")

    # 3) Mixed FP16/BF16 across layers -> safe decline.
    b0 = _fake_block(scale_dtype=mx.float16)
    b1 = _fake_block(scale_dtype=mx.bfloat16)
    b0._verify_route = lambda *a, **kw: None
    b1._verify_route = lambda *a, **kw: None
    mixed_inner = SimpleNamespace(
        layers=[SimpleNamespace(mlp=b0), SimpleNamespace(mlp=b1)],
        args=SimpleNamespace(hidden_size=2560),
    )
    res3 = route_kernel.install_route_tail(mixed_inner)
    assert res3 == {"installed": False, "reason": "mixed_stream_dtypes"}

    # 4) Mocked probe pass attaches `_mtplx_route_tail` to every layer without GPU calls.
    good0 = _fake_block(scale_dtype=mx.float16)
    good1 = _fake_block(scale_dtype=mx.float16)
    good0._verify_route = lambda *a, **kw: None
    good1._verify_route = lambda *a, **kw: None
    sentinel_tail = object()
    monkeypatch.setattr(route_kernel, "_bind_tail_only", lambda _dtype: sentinel_tail)
    monkeypatch.setattr(route_kernel, "_probe_tail_only_exact", lambda *_a, **_kw: (True, None))
    good_inner = SimpleNamespace(
        layers=[SimpleNamespace(mlp=good0), SimpleNamespace(mlp=good1)],
        args=SimpleNamespace(hidden_size=2560),
    )
    res4 = route_kernel.install_route_tail(good_inner)
    assert res4["installed"] is True
    assert res4["layers"] == 2
    assert good0._mtplx_route_tail is sentinel_tail
    assert good1._mtplx_route_tail is sentinel_tail
