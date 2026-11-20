from __future__ import annotations

import json
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from mtplx.draft_lm_head import _install_draft_lm_head
from mtplx.mtp_adapters import LoRALinear


class _TiedEmbeddingText(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        embedding = nn.Embedding(32, 32)
        embedding.weight = mx.ones((32, 32), dtype=mx.bfloat16)
        self.model = SimpleNamespace(
            embed_tokens=nn.QuantizedEmbedding.from_embedding(
                embedding,
                group_size=32,
                bits=4,
                mode="affine",
            )
        )
        self.args = SimpleNamespace(tie_word_embeddings=True)


class _StepMTPText(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        shared_head = nn.Linear(32, 64, bias=False)
        shared_head.weight = mx.ones((64, 32), dtype=mx.bfloat16)
        self.mtp = SimpleNamespace(
            layers=[
                SimpleNamespace(shared_head_head=shared_head),
            ]
        )
        self.lm_head = nn.Linear(32, 64, bias=False)


def test_install_draft_lm_head_supports_tied_quantized_embeddings() -> None:
    rt = SimpleNamespace(model=_TiedEmbeddingText())

    report = _install_draft_lm_head(rt, bits=4, group_size=32, mode="affine")
    head = rt.model._mtplx_draft_lm_head
    logits = head(mx.ones((1, 2, 32), dtype=mx.bfloat16))
    mx.eval(logits)

    assert report["source"] == "tied_embedding"
    assert report["reused_existing_quantization"] is True
    assert logits.shape == (1, 2, 32)


def test_a_full_tied_head_requantizes_across_a_chunk_boundary_with_the_same_bits():
    from mtplx.draft_lm_head import _make_embedding_as_linear_head
    from mtplx.kernels.expert_block.products import same

    base = nn.Embedding(8193, 128)
    base.weight = mx.random.normal(base.weight.shape, key=mx.random.key(103)).astype(mx.bfloat16)
    source = nn.QuantizedEmbedding.from_embedding(base, bits=6, group_size=64)
    dense = mx.dequantize(source.weight, source.scales, source.biases, bits=6, group_size=64)
    base.weight = dense.astype(mx.bfloat16)
    whole = nn.QuantizedEmbedding.from_embedding(base, bits=4, group_size=64)
    selected, report = _make_embedding_as_linear_head(source, bits=4, group_size=64, mode="affine")
    assert report["source"] == "tied_embedding" and not report["reused_existing_quantization"]
    for part in ("weight", "scales", "biases"):
        assert same(getattr(whole, part), getattr(selected, part))
    x = mx.random.normal((1, 3, 128), key=mx.random.key(42)).astype(mx.bfloat16)
    assert same(whole.as_linear(x), selected(x))


def test_compact_proposals_read_the_tied_rows_without_changing_the_target(monkeypatch, tmp_path):
    ids = [2, 5, 17, 31]
    vocab = tmp_path / "ids.json"
    vocab.write_text(json.dumps(ids))
    monkeypatch.setenv("MTPLX_FRSPEC_DRAFT", "1")
    monkeypatch.setenv("MTPLX_FRSPEC_VOCAB", str(vocab))
    monkeypatch.setenv("MTPLX_FRSPEC_LEGACY", "1")
    rt = SimpleNamespace(model=_TiedEmbeddingText())
    embedding = nn.Embedding(32, 32)
    embedding.weight = mx.random.normal((32, 32), key=mx.random.key(82)).astype(mx.bfloat16)
    rt.model.model.embed_tokens = nn.QuantizedEmbedding.from_embedding(embedding, group_size=32, bits=4)
    target = rt.model.model.embed_tokens
    x = mx.ones((1, 2, 32), dtype=mx.bfloat16)
    before = target.as_linear(x)
    report = _install_draft_lm_head(rt, bits=4, group_size=32, mode="affine")
    assert report["frspec"]["installed"]
    compact = rt.model._mtplx_draft_lm_head(x)
    assert bool(mx.array_equal(compact[..., ids].view(mx.uint16), before[..., ids].view(mx.uint16)))
    assert bool(mx.array_equal(target.as_linear(x).view(mx.uint16), before.view(mx.uint16)))
    assert bool(mx.all(compact[..., 0] < -1e20))


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_compact_dense_head_packs_only_ranked_rows_and_keeps_their_exact_weights(monkeypatch, tmp_path, tied, dtype):
    import mtplx.draft_lm_head as heads

    full = nn.Linear(128, 256, bias=False)
    full.weight = mx.random.normal(full.weight.shape, key=mx.random.key(39)).astype(dtype)
    text = SimpleNamespace(args=SimpleNamespace(tie_word_embeddings=tied))
    if tied:
        embed = nn.Embedding(256, 128)
        embed.weight = full.weight
        text.model = SimpleNamespace(embed_tokens=nn.QuantizedEmbedding.from_embedding(embed, bits=6, group_size=32))
    else:
        text.lm_head = nn.QuantizedLinear.from_linear(full, bits=6, group_size=32)
    ids = list(range(0, 256, 4))
    vocab = tmp_path / "ranked.json"
    vocab.write_text(json.dumps(ids))
    monkeypatch.delenv("MTPLX_FRSPEC_DRAFT", raising=False)
    monkeypatch.delenv("MTPLX_FRSPEC_LEGACY", raising=False)
    whole, _ = heads._make_requantized_head(
        text.model.embed_tokens if tied else text.lm_head, bits=4, group_size=64, mode="affine", dtype=dtype
    )
    made = []
    build = heads._requantize_in_row_chunks

    def counted(layer, **kwargs):
        made.append(layer.weight.shape[0])
        return build(layer, **kwargs)

    monkeypatch.setattr(heads, "_requantize_in_row_chunks", counted)
    rt = SimpleNamespace(model=text, dense_verify_default=True, draft_vocabulary=str(vocab))
    info = heads._install_draft_lm_head(rt, bits=4, group_size=64, mode="affine")
    assert info["frspec"]["source"] == "ranked_target_rows" and made == [len(ids)]
    for name in ("weight", "scales", "biases"):
        assert bool(mx.array_equal(getattr(text._mtplx_draft_lm_head.head, name), getattr(whole, name)[ids]))
    assert text._mtplx_draft_lm_head.head.scales.dtype == dtype
    x = mx.ones((1, 128), dtype=dtype)
    logits = text._mtplx_draft_lm_head(x)
    assert bool(mx.array_equal(logits[..., ids], whole(x)[..., ids]))
    probabilities = mx.softmax(logits.astype(mx.float32), axis=-1)
    assert bool(mx.all(mx.isfinite(probabilities)).item())
    assert float(mx.sum(probabilities[..., ids]).item()) == pytest.approx(1.0)
    assert made == [len(ids)]


@pytest.mark.skipif(not mx.metal.is_available(), reason="ranked affine Metal read")
@pytest.mark.parametrize("bits,group", [(4, 64), (5, 32), (6, 64), (8, 32)])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_same_format_ranked_draft_reads_the_resident_embedding(tmp_path, monkeypatch, bits, group, dtype):
    from mtplx.kernels import launch_cuts
    from mtplx.kernels.expert_block.products import same

    embed = nn.Embedding(256, 512)
    embed.set_dtype(dtype)
    owner = nn.QuantizedEmbedding.from_embedding(embed, bits=bits, group_size=group)
    text = SimpleNamespace(model=SimpleNamespace(embed_tokens=owner),
                           args=SimpleNamespace(tie_word_embeddings=True))
    ids = list(range(0, 256, 4))
    vocab = tmp_path / "rows.json"
    vocab.write_text(json.dumps(ids))
    runtime = SimpleNamespace(model=text, dense_verify_default=True, draft_vocabulary=str(vocab))
    monkeypatch.delenv("MTPLX_FRSPEC_DRAFT", raising=False)
    monkeypatch.delenv("MTPLX_FRSPEC_LEGACY", raising=False)
    monkeypatch.setenv(launch_cuts.ENV, "a")
    report = _install_draft_lm_head(runtime, bits=bits, group_size=group, mode="affine")
    assert report["frspec"]["storage"] == "indexed_source"
    indexed = text._mtplx_draft_lm_head.head
    assert indexed.projection is owner
    assert "weight" not in indexed
    for rows in (1, 3):
        x = mx.random.normal((1, rows, 512), key=mx.random.key(rows)).astype(dtype)
        expected = mx.quantized_matmul(x, owner.weight[ids], owner.scales[ids], owner.biases[ids],
                                       group_size=group, bits=bits, transpose=True)
        assert same(indexed(x), expected)
        assert same(mx.compile(indexed)(x), expected)


def test_install_draft_lm_head_quantizes_dense_linear_head() -> None:
    linear = nn.Linear(32, 64, bias=False)
    linear.weight = mx.ones((64, 32), dtype=mx.bfloat16)
    rt = SimpleNamespace(model=SimpleNamespace(lm_head=linear))

    report = _install_draft_lm_head(rt, bits=4, group_size=32, mode="affine")
    head = rt.model._mtplx_draft_lm_head
    logits = head(mx.ones((1, 2, 32), dtype=mx.bfloat16))
    mx.eval(logits)

    assert report["source"] == "dense_lm_head"
    assert report["reused_existing_quantization"] is False
    assert logits.shape == (1, 2, 64)


def test_install_draft_lm_head_quantizes_step_mtp_shared_heads() -> None:
    rt = SimpleNamespace(model=_StepMTPText())

    report = _install_draft_lm_head(rt, bits=3, group_size=32, mode="affine")
    head = rt.model.mtp.layers[0].shared_head_head
    logits = head(mx.ones((1, 2, 32), dtype=mx.bfloat16))
    mx.eval(logits)

    assert report["source"] == "step_mtp_shared_head"
    assert report["layers"][0]["layer"] == 0
    assert report["layers"][0]["draft_only"]["bits"] == 3
    assert head.bits == 3
    assert rt.model.lm_head.__class__ is nn.Linear
    assert logits.shape == (1, 2, 64)


def test_install_draft_lm_head_quantizes_lora_wrapped_step_shared_heads() -> None:
    rt = SimpleNamespace(model=_StepMTPText())
    original = rt.model.mtp.layers[0].shared_head_head
    rt.model.mtp.layers[0].shared_head_head = LoRALinear(original, rank=2)

    report = _install_draft_lm_head(rt, bits=3, group_size=32, mode="affine")
    wrapped = rt.model.mtp.layers[0].shared_head_head
    logits = wrapped(mx.ones((1, 2, 32), dtype=mx.bfloat16))
    mx.eval(logits)

    assert report["source"] == "step_mtp_shared_head"
    assert report["layers"][0]["wrapper"] == "LoRALinear"
    assert report["layers"][0]["draft_only"]["bits"] == 3
    assert isinstance(wrapped, LoRALinear)
    assert wrapped.base.bits == 3
    assert logits.shape == (1, 2, 64)


def test_install_draft_lm_head_shares_a_rotated_packed_target_head() -> None:
    """Bonsai's 2-bit rotated head is the draft head: never requantized.

    A 4-bit copy would be larger than the target head, and a copy made from
    the raw packed rows would skip the activation transform. The server calls
    this installer for every qwen3_next pack with a draft head, so it must
    not raise on the rotated layer either.
    """

    from mtplx.models.prism_hadamard_qwen35 import HadamardQuantizedLinear

    head = HadamardQuantizedLinear(1024, 64, block=1024)
    rt = SimpleNamespace(model=SimpleNamespace(lm_head=head))

    report = _install_draft_lm_head(rt, bits=4, group_size=64, mode="affine")

    assert rt.model._mtplx_draft_lm_head is head
    assert report["source"] == "rotated_packed_lm_head"
    assert report["reused_existing_quantization"] is True
    assert report["draft_only"]["bits"] == 2
    assert report["draft_only"]["group_size"] == 128
    logits = head(mx.ones((1, 2, 1024), dtype=mx.float16))
    mx.eval(logits)
    assert logits.shape == (1, 2, 64)

