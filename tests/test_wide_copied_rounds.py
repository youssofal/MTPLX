"""Rounds that check many copied words: where they stop, what a broken one leaves behind, and when a chat may have them."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.block_draft import serve_loop as loop
from mtplx.block_draft.chain import Sampler
from mtplx.block_draft.runtime import FastBlockDrafterRuntime
from mtplx.engine import runtime as engine

from tests.test_block_draft_serve import TargetHead, _build_widened_qwen4_runtime, _greedy_ar_reference, _make_drafter

#: Above temperature 0, where wide rounds run, with one word to choose from: the answer is known.
LIKELIEST = Sampler(temperature=1.0, top_p=1.0, top_k=1)
#: Rows of the rounds this Mac has, and one size between them.
WIDE = (16, 24, 40, 104) if nax_detect.nax_available() else (8, 16)
gpu = pytest.mark.skipif(mx.default_device() != mx.gpu or not engine.available(), reason="needs the native engine and a GPU")


class Copies:
    """Stands in for the engine's lane: offers the words the model writes next, with a wrong one at the places it is told.
    With ``rests`` the drafter writes every other round."""

    def __init__(self, model, prompt, rows, wrong, rests=False):
        self.model, self.words, self.rows, self.wrong, self.kept = model, list(prompt), rows, list(wrong), []
        self.rests, self.drafted = rests, False

    def __len__(self):
        return len(self.words)

    def wrote(self, words):
        self.words += words

    def propose(self, room):
        self.drafted = self.rests and not self.drafted
        if self.drafted or not self.wrong:
            return None
        rows = self.rows if room >= self.rows else 8
        draft = _greedy_ar_reference(self.model, self.words, rows - 1)
        if rows == self.rows and (at := self.wrong.pop(0)) is not None:
            draft[at] = (draft[at] + 1) % 100
        return engine.native_module().CopyDraft(draft, 10**6)

    def result(self, rows, kept, ms):
        assert ms or rows != self.rows  # the lane hears what a wide round cost, also one outside the engine
        self.kept.append((rows, kept))

    def ordinary(self, _words, _ms):
        pass

    def chat(self):
        return None

    def stats(self):
        return dict(rounds=0, offers=0, drafted=0, kept=0, own_kept=0, rewritten_rounds=0, ms_saved=0, by_rows={}, costs_ms={})


def _behind(model, prompt, words):
    """How far a word of the answer lies behind the best one after the words before it, read afresh: 0 for plain decoding,
    or as much as rounds of other widths round differently where two words are nearly even."""
    scores = model(mx.array([[*prompt, *words]]), cache=model.make_cache())[0, len(prompt) - 1 : -1].astype(mx.float32)
    return (scores.max(-1) - mx.take_along_axis(scores, mx.array(words)[:, None], -1)[:, 0]).max().item()


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE_QUIET_TOKENS", "0")
    rt = _build_widened_qwen4_runtime(tmp_path, seed=139)
    drafter = _make_drafter("pairwise", seed=149, hidden_size=64, intermediate_size=128, head_dim=16, tap_layers=[0, 2], block_size=8, window=200, is_causal=True)
    drafter_rt, prompt = FastBlockDrafterRuntime(drafter, TargetHead(rt.model)), [3, 9, 4, 22, 17, 8, 30, 31, 2, 64]

    def answer(copies, count, prompt=prompt, most=None, stop=(), saved=None):
        monkeypatch.setattr(loop, "_copy_lane", lambda *_, **__: (copies, None))
        monkeypatch.setattr(loop, "wide_round_widths", lambda rt: {copies.rows: 2.0})
        # These copies break as often as a test wants, and stay as wide.
        monkeypatch.setattr(loop, "Carried", lambda price: SimpleNamespace(most=lambda: max(price), saw=lambda rows, kept: None))
        monkeypatch.setattr(loop.BlockDraftTargetAdapter, "most_copied_rows", most or (lambda self, length, usual: copies.rows))
        out = loop.generate_block_draft(rt, prompt, drafter_rt=drafter_rt, sampler=LIKELIEST, max_tokens=count, stop_token_ids=frozenset(stop), verify_quiet=False, seed_explicit=False,
                                        capture_final_state=saved is not None, final_state_out=saved)
        assert len(out.tokens) == count or out.tokens[-1] in stop
        return out.tokens

    return SimpleNamespace(rt=rt, drafter_rt=drafter_rt, prompt=prompt, answer=answer, words=lambda n: _greedy_ar_reference(rt.model, prompt, n))


@gpu
@pytest.mark.parametrize("rows, rests", [*((rows, False) for rows in WIDE if rows < 104), (WIDE[1], True)])
def test_the_words_are_those_of_plain_decoding_wherever_a_copy_breaks(tiny, rows, rests):
    breaks = [None, *range(rows - 1), None]
    count = sum(rows if at is None else at + 1 for at in breaks) + (8 * len(breaks) if rests else 0) + 60
    tokens = tiny.answer(copies := Copies(tiny.rt.model, tiny.prompt, rows, breaks, rests), count)
    assert _behind(tiny.rt.model, tiny.prompt, tokens) < 0.01
    kept = [(kept, rows - 1 if at is None else at) for (_, kept), at in zip(copies.kept, breaks, strict=True)]
    # Two words that are nearly even may end a round before its wrong word.
    assert all(got <= planned for got, planned in kept) and sum(got == planned for got, planned in kept) >= 0.8 * len(kept)


@gpu
def test_a_wide_round_may_end_on_the_last_row_of_the_chats_memory_and_never_moves_it(tiny, monkeypatch):
    """Eight rows, then two rounds of 40 that end exactly where the memory does. The next round moves the chat."""

    class Every(set):
        __contains__ = lambda self, key: True

    monkeypatch.setattr(loop.BlockDraftTargetAdapter, "wide_rounds_ready", lambda self, ready=Every([0]): ready)
    most, verify, rounds = loop.BlockDraftTargetAdapter.most_copied_rows, loop.BlockDraftTargetAdapter.verify, []

    def watched(self, block, **how):
        before, length = self._cached_min_cap, int(self.length)
        step = verify(self, block, **how)
        rounds.append((len(block), length, before, self._cached_min_cap))
        return step

    prompt = [int(w) for w in np.random.default_rng(7).integers(1, 90, 2048 - 88)]
    monkeypatch.setattr(loop.BlockDraftTargetAdapter, "verify", watched)
    want = _greedy_ar_reference(tiny.rt.model, prompt, 130)
    assert tiny.answer(Copies(tiny.rt.model, prompt, 40, [None] * 6), 130, prompt=prompt, most=most) == want
    wide = [r for r in rounds if r[0] == 40]
    assert [r[1] for r in wide] == [2048 - 80, 2048 - 40] and all(before == after == 2048 for *_, before, after in wide)
    assert rounds[-1][3] == 4096


@gpu
@pytest.mark.parametrize("place", [3, 17, 30])
def test_a_stop_word_inside_a_wide_round_ends_the_saved_chat_there(tiny, place):
    """What was checked behind it is thrown away: right words or a wrong one there leave the same chat, bit for bit."""
    words = tiny.answer(Copies(tiny.rt.model, tiny.prompt, 40, [None]), 41)
    end = next(i for i in range(place, 39) if words[i] not in words[:i])
    chats = []
    for wrong in (None, end):
        tokens = tiny.answer(Copies(tiny.rt.model, tiny.prompt, 40, [wrong]), 200, stop=[words[end]], saved=(saved := {}))
        assert tokens == words[: end + 1] and saved["length"] == saved["ring"].end == len(tiny.prompt) + end
        chats.append([leaf for entry in saved["trunk_cache"] for leaf in entry.state if leaf is not None])
    assert len(chats[0]) > 4 and all(mx.array_equal(one, other, equal_nan=True).item() for one, other in zip(*chats, strict=True))


def _memory(chat):
    """Everything the next round reads: keys, values, pooled rows, recurrent states, the n-gram rows' own."""
    chat.flush_deferred_gdn()
    leaves, n = [], chat.length
    for entry in chat.cache:
        if hasattr(entry, "state_leaves"):
            keys, values, _, raw, pooled = entry.state_leaves
            leaves += [keys[..., :n, :], values[..., :n, :], raw[..., :n, :], pooled[..., : n // entry.ratio, :]]
        else:
            leaves += [mx.array(leaf) for leaf in entry.cache if leaf is not None]
    return leaves


@gpu
@pytest.mark.parametrize("rows", WIDE)
def test_what_a_broken_round_checked_behind_its_break_leaves_no_trace(tiny, rows):
    """Bit for bit, for a break after every row (of the widest ones around each block): what the round keeps does not
    depend on the words it throws away."""
    right, junk = tiny.words(rows + 1), [[7] * rows, [int(w) for w in np.random.default_rng(5).integers(1, 90, rows)]]
    chats = [loop.BlockDraftTargetAdapter(tiny.rt, tap_layers=[0, 2], block_size=8) for _ in junk]
    for chat in chats:
        chat.prefill(tiny.prompt, tail=1, reserve_tokens=rows * (rows + 3))
    for keep in range(1, rows + 1) if rows < 104 else (*range(1, 10), 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, *range(101, 105)):
        kept = []
        for chat, wrong in zip(chats, junk):
            step = chat.verify([*right[:keep], *wrong[keep:]], sampler=LIKELIEST, committed_tokens=1)
            taps, scores = mx.array(step.taps[:keep]), mx.array(step.logits[:keep])
            chat.commit(keep, committed_tokens=1)
            kept.append([taps, scores, *_memory(chat)])
        assert chats[0].length == chats[1].length and len(kept[0]) == len(kept[1]) > 4
        assert all(mx.array_equal(one, other, equal_nan=True).item() for one, other in zip(*kept)), keep


@gpu
def test_the_idle_server_proves_the_wide_rounds_and_only_then_a_chat_gets_them(tiny, monkeypatch):
    from mtplx import rehearsal

    monkeypatch.setattr(loop, "invented_tokens", lambda count: [w % 100 for w in rehearsal.invented_tokens(count)])  # words the tiny model knows

    def rehearse(**how):
        with rehearsal.rehearsing(**how) as idle:
            prompt, cache, held = loop.lay_out_rehearsal(tiny.rt, idle, tiny.prompt)
            walk = loop.start_walk(tiny.rt, tiny.drafter_rt, idle)
            loop.generate_block_draft(tiny.rt, prompt, drafter_rt=tiny.drafter_rt, sampler=LIKELIEST, max_tokens=1500, restored_cache=cache, restored_length=held, walk=walk)
        return walk

    def most():
        chat = loop.BlockDraftTargetAdapter(tiny.rt, tap_layers=[0, 2], block_size=8)
        chat.prefill(tiny.prompt, tail=1, reserve_tokens=1024)
        chat.verify([5] * 8, sampler=LIKELIEST, committed_tokens=1)
        chat.commit(8, committed_tokens=1)
        return chat.most_copied_rows(chat.length, 8)

    wide = max(loop.wide_round_widths(tiny.rt))
    assert rehearse().proved and most() == 8
    assert rehearse(wide=True).proved and most() == wide
    # The draft head has read a whole round of each width, so its steps for the pieces are there, too.
    assert ({64, 16, 8} if wide > 16 else {16, 8}) <= {key[0] for key in tiny.drafter_rt._observe_fns}


@pytest.mark.parametrize("rounds, usual", [(loop.WIDE_ROUNDS, 8), (loop.WIDE_ROUNDS_PORTABLE, 4)], ids=["with matrix units", "M1 to M4"])
def test_a_wide_round_waits_until_it_is_proven_for_this_chats_memory(monkeypatch, rounds, usual):
    monkeypatch.setattr(loop, "wide_round_widths", lambda rt: rounds)
    ready, memory, adapter = set(), {"rows": 8192}, loop.BlockDraftTargetAdapter
    chat = SimpleNamespace(rt=None, _can_compile_verify=True, smode_session=None, _cached_min_cap=8192, _rope_delta_arr=None,
                           wide_rounds_ready=lambda: ready, _cache_capacity_signature=lambda width: ("bank", memory["rows"], width))
    chat.wide_rounds_key = lambda: adapter.wide_rounds_key(chat)
    most, many = lambda length=4000: adapter.most_copied_rows(chat, length, usual), max(rounds)
    assert most() == usual
    ready.add(chat.wide_rounds_key())
    assert most() == many
    memory["rows"] = 16384  # a chat of another size runs rounds of its own
    assert most() == usual
    memory["rows"], chat._rope_delta_arr = 8192, object()  # and so does one with a picture
    assert most() == usual
    chat._rope_delta_arr = None
    assert most(8192 - many) == many
    assert most(8192 - many + 1) == usual  # it would have to move into larger memory first
    chat.smode_session = object()
    assert most() == usual


def test_the_widened_model_gets_wide_rounds_on_every_mac_and_no_other_model(monkeypatch):
    """Without matrix units the rows stay where the kernels of a check end."""
    model = lambda streams: SimpleNamespace(model=SimpleNamespace(args=SimpleNamespace(hc_count=streams), model=SimpleNamespace(layers=[])))
    monkeypatch.setattr(loop, "_text_model_of", lambda rt: rt.model)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    assert loop.wide_round_widths(model(4)) == loop.WIDE_ROUNDS and loop.wide_round_widths(model(1)) == {}
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    assert loop.wide_round_widths(model(4)) == loop.WIDE_ROUNDS_PORTABLE and loop.wide_round_widths(model(1)) == {}
    assert max(loop.WIDE_ROUNDS_PORTABLE) <= loop.WIDE_ROUND_FROM


@gpu
@pytest.mark.parametrize("temperature, chosen_seed, wide", [(1.0, False, True), (1.0, True, False), (0.0, False, False)])
def test_no_answer_that_must_come_out_the_same_again_gets_wide_rounds(tiny, monkeypatch, temperature, chosen_seed, wide):
    """They depend on how long the server was idle: temperature 0 and a chosen seed do without."""
    asked = []
    monkeypatch.setattr(loop, "wide_round_widths", lambda rt: loop.WIDE_ROUNDS)
    monkeypatch.setattr(loop, "_copy_lane", lambda *_, wide=None, **__: asked.append(wide) or (None, "asked"))
    loop.generate_block_draft(tiny.rt, tiny.prompt, drafter_rt=tiny.drafter_rt, sampler=Sampler(temperature, 1.0, 1), max_tokens=2, stop_token_ids=frozenset(), seed_explicit=chosen_seed)
    assert asked == [loop.WIDE_ROUNDS if wide else None]


@gpu
@pytest.mark.parametrize("rows", [16, 104])
def test_what_the_app_shows_of_the_drafter_stays_the_drafters(tiny, monkeypatch, rows):
    """It draws a bar for every place of a round and writes the drafter's sizes beside its name: a hundred copied words made
    a hundred bars. Words a round counts every round."""
    answers, write = [], loop.generate_block_draft
    monkeypatch.setattr(loop, "generate_block_draft", lambda *args, **how: answers.append(write(*args, **how)) or answers[-1])
    copies = Copies(tiny.rt.model, tiny.prompt, rows, [None, 5, None], rests=True)
    tokens, answer = tiny.answer(copies, 2 * rows + 60), answers[-1]
    assert sum(kept for _, kept in copies.kept) > rows
    drafted, accepted = answer.extra["drafted_by_depth"], answer.extra["accepted_by_depth"]
    assert len(drafted) == len(accepted) <= 7 and all(kept <= made for kept, made in zip(accepted, drafted)), (drafted, accepted)
    assert max(answer.extra["verify_width_counts"]) <= 8 and len(answer.accepted_histogram) == 8
    assert sum(answer.extra["verify_width_counts"].values()) == answer.rounds - len(copies.kept)
    assert answer.tokens_per_round == pytest.approx((len(tokens) - 1) / answer.rounds, abs=7 / answer.rounds)  # the last round is cut


@gpu
def test_the_rows_a_wide_round_kept_reach_the_draft_head_as_if_read_one_by_one(tiny):
    """In pieces whose steps are compiled once, or word by word: the same memory of the chat."""
    taps, rings = mx.random.normal((130, 128), key=mx.random.key(1)), []
    for pieces in ((5, 104, 21), (5, *[1] * 125)):
        ring, at = tiny.drafter_rt.new_ring(), 0
        for rows in pieces:
            tiny.drafter_rt.observe(ring, taps[at: at + rows], position=at)
            at += rows
        rings.append(ring)
    for one, other in zip((*rings[0].keys, *rings[0].values), (*rings[1].keys, *rings[1].values), strict=True):
        assert mx.abs(one - other).max().item() < 5e-3 * mx.abs(other).max().item()  # the matrix units round
    assert rings[0].end == rings[1].end == 130
