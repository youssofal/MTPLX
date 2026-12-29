"""A chat that went on writes its new rows to the SSD, not the whole chat again.

The rows of a chat are cut into files of so many tokens, found again by their content. Two kinds of rows were not: the
search index of the 35B's attention and every row of Nano have their tokens on axis 1, and only axis 2 was cut. A chat of
200,000 tokens wrote 640 MB of index at every save (26 December 2026).
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.cache_bank import codec
from mtplx.cache_bank.codec import decode_payload, decode_payload_prefix, encode_payload, encode_staged_payload, stage_payload
from mtplx.cache_bank.cold_tier import SessionBankColdTier
from mtplx.cache_state import CacheSnapshot


def _rows(seed: int, tokens: int) -> list[np.ndarray]:
    """Keys, values, index rows and pooled index rows of one attention layer of the 35B, and one layer of Nano."""

    draw = np.random.default_rng(seed).standard_normal
    return [draw((1, 2, tokens, 32)), draw((1, 2, tokens, 32)), draw((1, tokens, 16)), draw((1, tokens // 4, 16)), draw((1, tokens, 600))]


LONG = _rows(1, 24_000)


def _chat(tokens: int) -> SimpleNamespace:
    """The first ``tokens`` of the long chat, with a recurrent state of its own."""

    keys, values, raw, pooled, nano = LONG
    cut = [keys[:, :, :tokens], values[:, :, :tokens], raw[:, :tokens], pooled[:, : tokens // 4], nano[:, :tokens]]
    leaves = [mx.array(a.astype(np.float32)).astype(mx.bfloat16) for a in cut]
    state = mx.array(np.random.default_rng(tokens).standard_normal((1, 4, 32, 32)).astype(np.float32))
    return SimpleNamespace(
        token_ids=tuple(range(tokens)), cache_snapshot=CacheSnapshot(states=(tuple(leaves[:4]), (leaves[4],), (state,)), meta_states=(None, None, None)),
        logits=mx.zeros((1, 16)), hidden=None, mtp_history_snapshot=None, gdn_boundaries=[(tokens, CacheSnapshot(states=(None, None, (state,)), meta_states=(None,) * 3), None)], has_recurrent=True,
        session_id="chat", model_path="models/example", mtp_enabled=False, snapshot_epoch=tokens, mtp_snapshot_epoch=None, nbytes=sum(int(a.nbytes) for a in (*leaves, state)),
    )


def _same(a: mx.array, b: np.ndarray) -> bool:
    return mx.array_equal(a, mx.array(b.astype(np.float32)).astype(mx.bfloat16)).item()


@pytest.fixture
def tier(tmp_path):
    made = SessionBankColdTier(base_dir=tmp_path / "ssd", mode="on", min_prefix_tokens=2)
    yield made
    made.close()


@pytest.mark.parametrize("way", ["spill", "queue"])
def test_the_second_save_writes_the_new_rows(tier, monkeypatch, way):
    written: list[int] = []
    write = type(tier)._write_blob

    def noted(self, digest, raw):
        new = write(self, digest, raw)
        written.append(len(raw) if new else 0)
        return new

    monkeypatch.setattr(type(tier), "_write_blob", noted)

    def save(tokens: int) -> int:
        written.clear()
        assert tier.spill_entry(_chat(tokens)) if way == "spill" else tier.put_entry(_chat(tokens)) and tier.flush(timeout_s=30)
        return sum(written)

    token = 2 * (2 * 2 * 32 + 16 + 16 // 4 + 600)  # bytes of one token over all rows
    first, second = save(20_000), save(20_600)
    assert first >= 20_000 * token
    # 600 new tokens, and at most one file of each kind that was not full: 256 tokens of keys and values, 2,048 rows of the others
    assert 600 * token <= second <= 1.1 * (600 * token + 2 * (256 * 2 * 2 * 32 + 2048 * (16 + 16 + 600)))


def _encode(chat, *, staged: bool):
    parts = {k: getattr(chat, k) for k in ("cache_snapshot", "logits", "hidden", "mtp_history_snapshot", "gdn_boundaries", "has_recurrent")}
    return encode_staged_payload(stage_payload(**parts)) if staged else encode_payload(**parts)


def test_both_writers_cut_alike():
    chat = _chat(9_000)
    now, later = _encode(chat, staged=False), _encode(chat, staged=True)
    assert now.spec == later.spec and now.tensors == later.tensors
    layer = now.spec["cache_snapshot"]["states"]["items"][0]["items"]
    assert [(leaf["axis"], leaf["block_size"], len(leaf["blocks"])) for leaf in layer] == [(2, 256, 36), (2, 256, 36), (1, 2048, 5), (1, 2048, 2)]


@pytest.mark.parametrize("tokens", [1_000, 9_000, 20_600])
def test_the_whole_chat_comes_back_bit_for_bit(tokens):
    saved = _encode(_chat(tokens), staged=False)
    back = decode_payload(saved.spec, saved.tensors.__getitem__)
    keys, values, raw, pooled, nano = LONG
    (k, v, r, p), (n,), _state = back.cache_snapshot.states
    assert _same(k, keys[:, :, :tokens]) and _same(v, values[:, :, :tokens]) and _same(r, raw[:, :tokens])
    assert _same(p, pooled[:, : tokens // 4]) and _same(n, nano[:, :tokens])


def test_the_beginning_of_a_chat_comes_back_without_the_rest():
    chat = _chat(20_600)
    state = chat.gdn_boundaries[0][1]
    chat.gdn_boundaries = [(5_000, state, None), *chat.gdn_boundaries]
    saved, read = _encode(chat, staged=False), []

    def tensor(name):
        read.append(len(saved.tensors[name]))
        return saved.tensors[name]

    back = decode_payload_prefix(saved.spec, tensor, cache_prefix_len=5_000, boundary_prefix_len=5_000)
    keys, _values, raw, pooled, _nano = LONG
    k, _v, r, p = back.cache_snapshot.states[0]
    assert _same(k, keys[:, :, :5_000]) and _same(r, raw[:, :5_000])
    assert p.shape[1] >= 5_000 // 4 and _same(p[:, : 5_000 // 4], pooled[:, : 5_000 // 4])  # the layer takes the rows its keys cover
    assert sum(read) < 0.45 * sum(map(len, saved.tensors.values()))


T = 2_600  # tokens
FAMILIES = {  # what one layer of each kind hands to the store, read off the real models: the rows of the tokens, then the states that do not grow
    "Qwen4 35B": ([(1, 2, T, 256), (1, T, 128), (1, T // 4, 128)], [(1, 3, 8192), (1, 9, 8192), (1, 32, 128, 128)]),
    "Flash-Next": ([(1, 2, T, 256), (1, T, 128), (1, T // 4, 128)], [(1, 3, 10240), (1, 48, 128, 128)]),
    "Qwen 27B": ([(1, 4, T, 256)], [(1, 3, 10240), (1, 48, 128, 128)]),
    "Qwen 4B": ([(1, 4, T, 256)], [(1, 3, 8192), (1, 32, 128, 128)]),
    "Nano": ([(1, T, 528), (1, T, 132), (1, T, 512)], [(1, 3, 16896), (1, 24, 64, 128)]),
    "Inkling": ([(1, 8, T, 128)], [(1, 3, 3072), (1, 3, 2304), (1, 3, 1024)]),
}


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("family", FAMILIES)
def test_only_tokens_are_cut_into_files(monkeypatch, family, staged):
    """The convolution states of the 35B's 30 recurrent layers, at every saved place of a chat, were cut along their 8,192 channels, and the word scores
    along the words: 13,000 of a chat's 17,500 files, for 20 MB. Whoever quit the app waited for them. A chat saved that way comes back all the same."""

    draw, (tokens, states) = np.random.default_rng(7), FAMILIES[family]
    leaves = [mx.array(draw.standard_normal(shape).astype(np.float32)).astype(mx.bfloat16) for shape in [*tokens, *states, (1, 1, 8192), (1, 248_320)]]
    chat = _chat(T)
    chat.cache_snapshot, chat.gdn_boundaries, chat.hidden, chat.logits = CacheSnapshot(states=(tuple(leaves[:-2]),), meta_states=(None,)), [], leaves[-2], leaves[-1]

    def comes_back(saved):
        back = decode_payload(saved.spec, saved.tensors.__getitem__)
        return all(mx.array_equal(a, b).item() for a, b in zip([*back.cache_snapshot.states[0], back.hidden, back.logits], leaves, strict=True))

    saved = _encode(chat, staged=staged)
    files = [-(-T // 256) if len(shape) == 4 else -(-shape[1] // 2048) for shape in tokens]
    assert len(saved.tensors) == sum(files) + len(states) + 2 and comes_back(saved)

    cut = codec.tokens_per_file
    monkeypatch.setattr(codec, "tokens_per_file", lambda shape, block, axis=None: cut(shape, block, axis) or ((2, block) if len(shape) == 3 and shape[2] >= 2 * block else None))
    before = _encode(chat, staged=staged)
    assert len(before.tensors) > len(saved.tensors) + 30 and comes_back(before)
