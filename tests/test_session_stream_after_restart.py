"""A conversation the session registry no longer holds (the server restarted, or it was evicted
idle) still has its entries in the bank. Every turn whose ids the splice once served differs from
the client's re-render, so without a stream to compare with, the first turn after a restart leaves
every stored entry at the first such turn and reads the rest again. The gate now takes that
conversation's stored stream from the bank (RAM, then the SSD manifest) for Inkling.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from mtplx.cache_bank import SessionBankColdTier
from mtplx.cache_state import CacheSnapshot
from mtplx.server import openai as oa
from mtplx.session_bank import SessionBank
from mtplx.tokenizers.qwen4_encoder import QWEN4_CONTROL_TOKENS

from tests.test_inkling_committed_turns import PREFIX, RESULT, InklingTokenizer, answer

MODEL = Path("models/example")


def _runtime():
    return SimpleNamespace(model_path=MODEL, mtp_enabled=True)


def _bank(cold=None):
    return SessionBank(max_entries=16, max_bytes=1 << 20, per_session_max_bytes=1 << 20, cold_tier=cold)


def _put(bank, token_ids, session_id):
    return bank.put_snapshot(
        runtime=_runtime(),
        token_ids=list(token_ids),
        cache_snapshot=CacheSnapshot(states=(), meta_states=()),
        logits=None,
        hidden=None,
        session_id=session_id,
        snapshot_epoch=len(token_ids),
        nbytes_override=128,
    )


def test_the_ssd_manifest_gives_the_conversations_entry_that_shares_the_most(tmp_path):
    cold = SessionBankColdTier(base_dir=tmp_path / "bank", mode="on", min_prefix_tokens=2)
    try:
        bank = _bank(cold)
        _put(bank, range(1, 30), "s1")
        _put(bank, list(range(1, 30)) + [50, 51, 52], "s1")
        _put(bank, list(range(1, 30)) + [60, 61, 62, 63, 64], "s2")
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()
        prompt = list(range(1, 30)) + [50, 51, 70]
        assert cold.session_stream("s1", model_path=str(MODEL), prompt=prompt) == tuple(range(1, 30)) + (50, 51, 52)
        assert bank.session_stream("s1", model_path=str(MODEL), prompt=prompt) == tuple(range(1, 30)) + (50, 51, 52)
        # Never another conversation's entry, another model's, or a session it does not know.
        assert cold.session_stream("s3", model_path=str(MODEL), prompt=prompt) == ()
        assert cold.session_stream("s1", model_path="models/other", prompt=prompt) == ()
        assert bank.session_stream(None, model_path=str(MODEL), prompt=prompt) == ()
    finally:
        cold.close()


def test_ram_entries_answer_first_and_the_longer_shared_prefix_wins(tmp_path):
    cold = SessionBankColdTier(base_dir=tmp_path / "bank", mode="on", min_prefix_tokens=2)
    try:
        bank = _bank(cold)
        _put(bank, list(range(1, 30)) + [50], "s1")
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()
        _put(bank, list(range(1, 30)) + [50, 51, 52, 53], "s1")  # RAM only
        prompt = list(range(1, 30)) + [50, 51, 52, 53, 54]
        assert bank.session_stream("s1", model_path=str(MODEL), prompt=prompt) == tuple(range(1, 30)) + (50, 51, 52, 53)
    finally:
        cold.close()


def _restarted(stream, *, tokenizer=None):
    """A gate state whose registry holds no conversation and whose bank holds `stream`."""
    bank = SimpleNamespace(session_stream=lambda session_id, *, model_path, prompt: tuple(stream) if session_id == "s1" else ())
    return SimpleNamespace(
        args=SimpleNamespace(strip_assistant_reasoning_history=False),
        sessions=SimpleNamespace(resolve_session_id=lambda **kw: ("s1", "header.x-mtplx-session-id"),
                                 peek=lambda sid: None, bank=bank),
        runtime=SimpleNamespace(tokenizer=tokenizer or InklingTokenizer(), model_path=MODEL),
    )


def _gate(state, prompt):
    request = oa.ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "Make the game."}])
    observed: dict = {}
    result = oa._maybe_canonicalize_committed_reasoning(
        state, messages=request.messages, prompt_ids=list(prompt), headers={}, metadata={}, request=request,
        thinking_enabled=True, reasoning_effort="xhigh", tools=None, tool_choice=None, tool_prompt_mode="native",
        template_observability={}, request_observability=observed,
    )
    return result, observed.get("committed_reasoning_canonicalization")


def test_after_a_restart_the_gate_compares_the_resent_history_with_the_banked_stream(monkeypatch):
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    banked = PREFIX + answer(model=True)
    prompt = PREFIX + answer(model=False) + RESULT
    result, outcome = _gate(_restarted(banked), prompt)
    assert result is not None and result[1] == banked + RESULT
    assert outcome["committed_source"] == "bank" and outcome["cp_spliced"] == len(banked)


def test_a_new_conversation_after_a_restart_is_left_alone(monkeypatch):
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    result, outcome = _gate(_restarted(()), PREFIX + answer(model=False) + RESULT)
    assert result is None and outcome is None


def test_other_families_recover_bank_stream_after_restart(monkeypatch):
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    plain = SimpleNamespace(decode=InklingTokenizer().decode)  # no inkling_protocol
    banked = PREFIX + answer(model=True)
    result, outcome = _gate(_restarted(banked, tokenizer=plain), PREFIX + answer(model=False) + RESULT)
    assert result is not None and outcome["applied"] is True
    assert outcome["committed_source"] == "bank"
    assert outcome["cp_spliced"] == 97 and outcome["cp_spliced"] > outcome["cp_raw"]
    assert result[1][:97] == banked[:97] and result[1][-len(RESULT):] == RESULT
    # Fail closed when the bank holds no stream for the restarted non-Inkling session.
    result_empty, outcome_empty = _gate(_restarted((), tokenizer=plain), PREFIX + answer(model=False) + RESULT)
    assert result_empty is None and outcome_empty is None


class Qwen4Tokenizer:
    """One id a character, and one for each of Qwen4's marks."""

    marks = {mark: 0x110000 + index for index, mark in enumerate(QWEN4_CONTROL_TOKENS)}
    signs = {number: mark for mark, number in marks.items()}

    def convert_tokens_to_ids(self, mark):
        return self.marks.get(mark)

    def encode(self, text, add_special_tokens=False):
        return [ord(sign) for sign in text]

    def decode(self, ids, **_kwargs):
        return "".join(self.signs.get(number) or chr(number) for number in ids)


def test_a_qwen4_chat_gets_its_thinking_back_after_a_restart():
    """The app sends its chats without the thinking. While the server runs, a store puts it back; after a
    start that store is empty, and a chat of any length was read again from its first answer on, saved or not."""
    tokenizer = Qwen4Tokenizer()
    call = {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "mars.txt"}'}}
    talk = [
        {"role": "user", "content": "Why is the sky blue?"},
        {"role": "assistant", "content": "Air scatters it.", "reasoning_content": "Rayleigh.\nShort waves."},
        {"role": "user", "content": "And on Mars?"},
        {"role": "assistant", "content": "I look it up.", "reasoning_content": "Dust?", "tool_calls": [call]},
        {"role": "tool", "content": "Dust.", "tool_call_id": "c1"},
        {"role": "user", "content": "And on Titan?"},
    ]

    def told(turns, *, thinking, **kwargs):
        turns = [oa.ChatMessage(**{k: v for k, v in t.items() if thinking or k != "reasoning_content"}) for t in turns]
        return turns, oa._encode_messages(
            tokenizer, turns, enable_thinking=True, reasoning_effort="xhigh", qwen4_model_type="qwen4_moe", **kwargs)

    def ask(turns, *, session=None):
        saved = told(talk[:4], thinking=True, add_generation_prompt=False)[1]
        state = _restarted(saved, tokenizer=tokenizer)
        state.runtime.config = {"model_type": "qwen4_moe"}
        state.sessions.peek = lambda sid: session and SimpleNamespace(committed_token_ids=saved)
        messages, prompt = told(turns, thinking=False)
        observed: dict = {}
        result = oa._maybe_canonicalize_committed_reasoning(
            state, messages=messages, prompt_ids=prompt, headers={"x-mtplx-session-id": "s1"}, metadata={},
            request=oa.ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "x"}]),
            thinking_enabled=True, reasoning_effort="xhigh", tools=None, tool_choice=None, tool_prompt_mode="native",
            template_observability={}, request_observability=observed, session_id="s1", session_source="header.x-mtplx-session-id")
        store, later = oa._qwen4_reasoning_store(state), [*turns, {"role": "assistant", "content": "Haze."}, {"role": "user", "content": "And Venus?"}]
        return result, observed.get("committed_reasoning_canonicalization"), store.lookup_for_messages(told(later, thinking=False)[0], session_id="s1")

    result, outcome, next_turn = ask(talk)
    assert result[1] == told(talk, thinking=True)[1]  # what the server would have been asked without the restart
    assert outcome["applied"] and outcome["committed_source"] == "bank" and outcome["turns_substituted"] == 2
    assert next_turn == {1: "Rayleigh.\nShort waves.", 3: "Dust?"}

    edited = [*talk[:3], {**talk[3], "content": "Something else."}, *talk[4:]]
    result, outcome, next_turn = ask(edited)
    assert result[1] == told([*edited[:3], {**edited[3], "reasoning_content": ""}, *edited[4:]], thinking=True)[1]
    assert outcome["turns_substituted"] == 1 and next_turn == {1: "Rayleigh.\nShort waves."}

    # While the server runs, the store has done it before this gate, which stays out of it.
    assert ask(talk, session=True)[2] == {}


def test_a_chat_is_read_once_when_its_thinking_comes_back(monkeypatch):
    """Every answer used to read the whole chat before it again: with ten pictures and a hundred answers the
    first answer after a restart waited 9 s for that. The entries are the ones each answer writes by itself."""
    talk = []
    for turn in range(4):
        picture = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,QUJ{turn}"}}
        calls = [{"id": f"{turn}{n}", "type": "function", "function": {"name": "look", "arguments": "{}"}} for n in "ab"]
        talk += [
            {"role": "user", "content": [{"type": "text", "text": f"Question {turn}"}, picture]},
            {"role": "assistant", "content": f"I look {turn}.", "tool_calls": calls},
            *({"role": "tool", "content": f"seen {call['id']}", "tool_call_id": call["id"]} for call in reversed(calls)),
            {"role": "assistant", "content": f"Answer {turn}"},
        ]
    messages = [oa.ChatMessage(**message) for message in talk]
    thought = {at: f"thinking {at}" for at, message in enumerate(messages) if message.role == "assistant" and at != 6}
    one_by_one, at_once = oa._Qwen4StoredReasoningStore(), oa._Qwen4StoredReasoningStore()
    for at, text in thought.items():
        one_by_one.record(session_id="s", content=messages[at].content, tool_calls=messages[at].tool_calls,
                          reasoning=text, preceding_messages=messages[:at])

    read, digest = [], oa._Qwen4StoredReasoningStore._bytes_digest
    monkeypatch.setattr(oa._Qwen4StoredReasoningStore, "_bytes_digest", staticmethod(lambda raw: read.append(raw) or digest(raw)))
    at_once.record_committed(
        [oa._copy_chat_message(m, **{oa._COMMITTED_REASONING_FIELD: thought[at]}) if at in thought else m for at, m in enumerate(messages)],
        session_id="s",
    )
    assert at_once._by_session == one_by_one._by_session and len(at_once._by_session["s"]) == 7
    assert len(read) == 4


def test_a_chat_of_more_than_256_answers_keeps_the_thinking_of_its_first():
    """The store let go of it at the 257th, and from then on every turn read the whole chat again."""
    store, talk = oa._Qwen4StoredReasoningStore(), []
    for turn in range(300):
        talk.append(oa.ChatMessage(role="user", content=f"Question {turn}"))
        store.record(session_id="s", content=f"Answer {turn}", tool_calls=None, reasoning=f"thinking {turn}", preceding_messages=talk[-1:])
        talk.append(oa.ChatMessage(role="assistant", content=f"Answer {turn}"))
    assert store._by_session["s"][0][1] == "thinking 0" and len(store._by_session["s"]) == 300


def test_a_thought_comes_back_only_where_everything_before_it_is_the_same():
    """Answers and calls are compared by their place, and short ones repeat. A thought about a question that was edited
    since, about another tool result, or from another chat of the same user stood before the new words, and the store
    kept it there. The thinking a client sends itself was replaced by that of another try."""
    tokenizer = Qwen4Tokenizer()
    call = {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "log.txt"}'}}

    def turn(role, content, thinking=None, **more):
        return {"role": role, "content": content, **({"reasoning_content": thinking} if thinking else {}), **more}

    def told(turns, **kwargs):
        turns = [oa.ChatMessage(**one) for one in turns]
        return turns, oa._encode_messages(
            tokenizer, turns, enable_thinking=True, reasoning_effort="xhigh", qwen4_model_type="qwen4_moe", **kwargs)

    def ask(saved, sent):
        state = _restarted(told(saved, add_generation_prompt=False)[1], tokenizer=tokenizer)
        state.runtime.config = {"model_type": "qwen4_moe"}
        messages, prompt = told(sent)
        result = oa._maybe_canonicalize_committed_reasoning(
            state, messages=messages, prompt_ids=prompt, headers={"x-mtplx-session-id": "s1"}, metadata={},
            request=oa.ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "x"}]),
            thinking_enabled=True, reasoning_effort="xhigh", tools=None, tool_choice=None, tool_prompt_mode="native",
            template_observability={}, session_id="s1", session_source="header.x-mtplx-session-id")
        bare = [oa.ChatMessage(**{k: v for k, v in one.items() if k != "reasoning_content"}) for one in sent]
        return result[1] if result else prompt, oa._qwen4_reasoning_store(state).lookup_for_messages(bare, session_id="s1")

    first, why = [turn("user", "Is water wet?"), turn("assistant", "Mostly.", "Covered by liquid.")], turn("user", "Why?")
    paul, fire = turn("user", "Is Paul nice?"), turn("user", "Is fire hot?")
    asked = [first[0], turn("assistant", "Mostly.")]
    served, store = ask([*first, paul, turn("assistant", "Yes.", "They mean Paul.")], [*asked, fire, turn("assistant", "Yes."), why])
    assert served == told([*first, fire, turn("assistant", "Yes."), why])[1]
    assert store == {1: "Covered by liquid."}

    look = [turn("user", "Look."), turn("assistant", "", "I open it.", tool_calls=[call])]
    seen = [look[0], turn("assistant", "", tool_calls=[call])]
    full, fine = (turn("tool", text, tool_call_id="c1") for text in ("disk full", "all fine"))
    served, store = ask([*look, full, turn("assistant", "Done.", "The disk is full.")], [*seen, fine, turn("assistant", "Done."), why])
    assert served == told([*look, fine, turn("assistant", "Done."), why])[1]
    assert store == {1: "I open it."}

    own = [first[0], turn("assistant", "Mostly.", "Another try, which the user saw."), why]
    assert ask(first, own) == (told(own)[1], {})


def test_an_image_conversation_restored_after_a_restart_keeps_its_repair():
    """The image gate checks a repaired prompt against the stream the gate compared with: the
    bank's, when the conversation is not in the registry (otherwise every repair that crosses an
    image the restarted conversation holds would be refused)."""
    from tests.test_vision_session_restore import (
        DIGEST_A, PAD, VISION_END, VISION_START, _keyed, _one_image_splice,
    )

    raw = [1, 2, 9, VISION_START, PAD, VISION_END, 5]
    raw_keyed = _keyed(raw, (DIGEST_A, 1))
    repaired = [1, 2, 3, 4, *raw_keyed[3:6], 6]  # the stretch after the image is the conversation's own
    held = list(repaired)

    def state(tokenizer):
        bank = SimpleNamespace(session_stream=lambda session_id, *, model_path, prompt: tuple(held))
        return SimpleNamespace(
            _vision_spec_cache=SimpleNamespace(image_token_id=PAD),
            sessions=SimpleNamespace(peek=lambda _sid: None, bank=bank),
            runtime=SimpleNamespace(tokenizer=tokenizer, model_path=MODEL),
        )

    def gate(tokenizer):
        receipt = {"enabled": True, "canonicalized": False, "refused": None}
        served = oa._vision_gate_canonicalization(
            state(tokenizer), raw_keyed=raw_keyed, canonicalized=(["canon"], repaired), splice=_one_image_splice(),
            canon_observability={"committed_reasoning_canonicalization": {"applied": True}},
            template_observability={}, receipt=receipt, session_id="s1",
        )
        return served, receipt

    served, receipt = gate(InklingTokenizer())
    assert served is not None and receipt["canonicalized"] is True
    assert receipt["session_committed_tokens"] == len(held)
    # Non-Inkling families also recover their banked stream post-restart and pass the image gate.
    plain = SimpleNamespace(decode=InklingTokenizer().decode)
    served, receipt = gate(plain)
    assert served is not None and receipt["canonicalized"] is True
    assert receipt["session_committed_tokens"] == len(held)
    # Without a banked stream, crossing an image still fails closed.
    held.clear()
    served, receipt = gate(plain)
    assert served is None and receipt["refused"] == "canonicalization_crossed_an_image_not_in_the_session"
