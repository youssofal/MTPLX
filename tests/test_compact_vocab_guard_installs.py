"""A real draft-head install opens the compact-table guard, with the memory it keeps.

No test here sets ``_mtplx_frspec_saved_head`` itself: each runs the install the
runtime runs (``draft_lm_head._install_draft_lm_head``) on real quantized heads
and asks ``compact_vocab_guard.open_for`` what a request would get. The extra
bytes are the saved full head's arrays that neither the trunk's own head nor
the table already holds.
"""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from mtplx import compact_vocab_guard
from mtplx.draft_lm_head import _install_draft_lm_head

VOCAB = "builtin:qwen38-code-64k"
ROWS = 248_320
DIMS = 64


def _arrays(module):
    return {id(array): array for _, array in tree_flatten(module.parameters())} if module is not None else {}


def _extra_bytes(saved, *resident):
    held = set()
    for module in resident:
        held |= set(_arrays(module))
    return sum(array.nbytes for key, array in _arrays(saved).items() if key not in held)


def _quantized_head(bits, dtype=mx.bfloat16):
    dense = nn.Linear(DIMS, ROWS, bias=False)
    dense.set_dtype(dtype)
    return nn.QuantizedLinear.from_linear(dense, group_size=64, bits=bits)


@pytest.fixture(autouse=True)
def table_on(monkeypatch):
    for name in ("MTPLX_FRSPEC_DRAFT", "MTPLX_FRSPEC_LEGACY", "MTPLX_COMPACT_VOCAB_GUARD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MTPLX_QWEN4_LAUNCH_CUTS", "a")


def _opened(rt):
    text = rt.model
    guard = compact_vocab_guard.open_for(rt)
    assert guard is not None, "a real install must leave the guard a full head to move to"
    saved = text._mtplx_frspec_saved_head
    logits = saved(mx.ones((1, 1, DIMS), dtype=mx.bfloat16))
    mx.eval(logits)
    assert logits.shape[-1] == ROWS
    return saved


@pytest.mark.parametrize("bits", [4, 8])
def test_the_dense_tied_install_keeps_the_embedding_it_already_shares(bits):
    # The 4B: a tied embedding the draft head reads as its projection; at 4 bits the
    # draft head reuses it, at another width the table's rows are cut from it.
    dense = nn.Embedding(ROWS, DIMS)
    dense.set_dtype(mx.bfloat16)
    embedding = nn.QuantizedEmbedding.from_embedding(dense, group_size=64, bits=bits)
    text = SimpleNamespace(model=SimpleNamespace(embed_tokens=embedding), args=SimpleNamespace(tie_word_embeddings=True))
    rt = SimpleNamespace(model=text, dense_verify_default=True, routed_moe_lane=False, draft_vocabulary=VOCAB)
    report = _install_draft_lm_head(rt, bits=4, group_size=64, mode="affine")
    assert report["frspec"]["installed"], report
    saved = _opened(rt)
    assert _extra_bytes(saved, embedding) == 0


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_the_dense_untied_install_keeps_the_target_head_it_was_cut_from(dtype):
    # The 9B and its FP16 sibling: a 6-bit target head, the table built from its ranked rows.
    lm_head = _quantized_head(6, dtype)
    text = SimpleNamespace(lm_head=lm_head, model=SimpleNamespace(), args=SimpleNamespace(tie_word_embeddings=False))
    rt = SimpleNamespace(model=text, dense_verify_default=True, routed_moe_lane=False, draft_vocabulary=VOCAB)
    report = _install_draft_lm_head(rt, bits=4, group_size=64, mode="affine")
    assert report["frspec"]["installed"] and report["frspec"]["source"] == "ranked_target_rows", report
    saved = _opened(rt)
    assert saved is lm_head and _extra_bytes(saved, lm_head) == 0


def test_the_routed_install_opens_the_guard_and_names_what_it_keeps(record_property):
    # The 35B: an 8-bit target head and the configured 4-bit draft head the table is cut from.
    lm_head = _quantized_head(8)
    text = SimpleNamespace(lm_head=lm_head, _mtplx_uses_configured_draft_head=True)
    rt = SimpleNamespace(model=text, routed_moe_lane=True, draft_vocabulary=VOCAB)
    report = _install_draft_lm_head(rt, bits=4, group_size=64, mode="affine")
    assert report["frspec"]["installed"], report
    saved = _opened(rt)
    compact = text._mtplx_frspec_draft_head
    extra = _extra_bytes(saved, lm_head, compact)
    # A table that indexes its source keeps nothing new; copied rows keep the draft head they came from.
    storage = report["frspec"]["storage"]
    if storage == "indexed_source":
        assert extra == 0
    print(f"routed saved head: storage {storage}, extra {extra} bytes")
    record_property("routed_saved_head_extra_bytes", extra)
    record_property("routed_table_storage", storage)
