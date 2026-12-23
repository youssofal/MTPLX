"""A resent history whose conversation has no stream under its own id.

Hermes sends no session id: in a running server the registry finds its conversation by the prompt,
but after a restart (or an idle eviction) its next request is a new session, so the gate had no
stream to compare with and the history it resent left the bank at the first answer whose ids the
splice once served. Everything after that answer was read again (T1, 21 Nov). A client that forks a
conversation under a new id is the same case. The gate now takes the bank's streams that share the
prompt into its first answer, whatever conversation stored them, and serves their turns only where
they say exactly what the client sent: reasoning included, nothing put back.
"""

from __future__ import annotations

from types import SimpleNamespace

from mtplx.cache_bank import SessionBankColdTier
from mtplx.models.inkling import protocol
from mtplx.server import openai as oa

from tests.test_inkling_committed_turns import (
    FILE, PREFIX, RESULT, InklingTokenizer, answer, message,
)
from tests.test_session_stream_after_restart import MODEL, _bank, _put

BANKED = PREFIX + answer(model=True)  # the conversation as the bank holds it: the model's own ids
RESENT = PREFIX + answer(model=False) + RESULT  # as Hermes sends it after the restart


def _state(shared, *, tokenizer=None, calls=None, registry=None, session_id="anon-new", session_source="new"):
    """A gate state that resolves a session (defaulting to a new anonymous session whose registry
    holds nothing unless `registry`), whose bank holds nothing under that id and `shared` by
    shared prefix."""

    def shared_streams(prompt, *, model_path, min_shared, limit=4):
        if calls is not None:
            calls.append(min_shared)
        return [tuple(s) for s in shared if oa.common_prefix_len(prompt, s) >= min_shared][:limit]

    bank = SimpleNamespace(session_streams=lambda session_id, **kw: [],
                           session_stream=lambda session_id, **kw: (),
                           shared_streams=shared_streams)
    session = SimpleNamespace(committed_token_ids=tuple(registry)) if registry is not None else None
    return SimpleNamespace(
        args=SimpleNamespace(strip_assistant_reasoning_history=False),
        sessions=SimpleNamespace(resolve_session_id=lambda **kw: (session_id, session_source),
                                 peek=lambda sid: session, bank=bank),
        runtime=SimpleNamespace(tokenizer=tokenizer or InklingTokenizer(), model_path=MODEL),
    )


def _gate(
    state,
    prompt,
    *,
    thinking=True,
    compared=None,
    headers=None,
    session_id=None,
    session_source=None,
    strip_tool_call_preamble_text=False,
):
    request = oa.ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "Make the game."}])
    observed: dict = {}
    result = oa._maybe_canonicalize_committed_reasoning(
        state, messages=request.messages, prompt_ids=list(prompt), headers=headers or {}, metadata={}, request=request,
        thinking_enabled=thinking, reasoning_effort="xhigh", tools=None, tool_choice=None,
        tool_prompt_mode="native", template_observability={}, request_observability=observed,
        strip_tool_call_preamble_text=strip_tool_call_preamble_text,
        compared_stream=compared, session_id=session_id, session_source=session_source,
    )
    return result, observed.get("committed_reasoning_canonicalization")


def test_an_anonymous_conversation_after_a_restart_is_served_from_the_stream_it_shares(monkeypatch):
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    compared: list = []
    result, outcome = _gate(_state([BANKED]), RESENT, compared=compared)
    assert result is not None and result[1] == BANKED + RESULT
    assert outcome["applied"] is True and outcome["committed_source"] == "bank_prefix"
    assert outcome["cp_spliced"] == len(BANKED)
    assert compared == [tuple(BANKED)]  # the image gate judges a repair against the same stream


def test_another_conversations_reasoning_is_never_put_back(monkeypatch):
    """The same task and the same call, written after other reasoning: in the conversation's own
    stream the gate puts the model's reasoning back; a stream found by its prefix alone may be
    another conversation's, so the turn is served only when it says exactly what was sent."""
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    other = PREFIX + answer(model=True, reasoning="Write the file, then test it.\n")
    result, outcome = _gate(_state([other]), RESENT)
    assert result is None
    assert outcome["applied"] is False and outcome["token_splice"]["stopped"] == "reasoning_changed"
    # The conversation's own stream (found under its id, or held by the registry) still puts it back.
    result, outcome = _gate(_state([], registry=other), RESENT)
    assert result is not None and outcome["token_splice"]["put_back_turns"] == 1


def test_another_conversations_drifted_tool_header_is_never_put_back(monkeypatch):
    """Cross-session shared-prefix streams (`bank_prefix`, strict mode) must never inject another
    conversation's drifted tool header even when the caller supplies an explicit session header;
    only the conversation's own explicit `x-mtplx-session-id` stream reconciles it, and only with
    matching reasoning and visible text."""
    from tests.test_inkling_committed_turns import _tool_turn

    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    args = {"path": "snake.py"}
    res = message("tool", "ok", name="read")
    other = PREFIX + _tool_turn("read", args, header="tools", model=True)
    resent = PREFIX + _tool_turn("read", args) + res
    for state in (
        _state([other]),
        _state([other], session_id="s-other", session_source="header.x-mtplx-session-id"),
        _state([], registry=other),  # source="new": never reconciles drifted header
    ):
        result, outcome = _gate(state, resent)
        assert result is None
        assert outcome["applied"] is False
        assert outcome["token_splice"]["stopped"] == "tool_call_changed"
        assert outcome["token_splice"]["tool_call_mismatch"] == "header"
        assert "reconciled_tool_headers" not in outcome["token_splice"]
    # Explicit same-session stream restores it when reasoning & visible match.
    result, outcome = _gate(
        _state([], registry=other, session_id="s-own", session_source="header.x-mtplx-session-id"),
        resent,
    )
    assert result is not None and result[1] == other + res
    assert outcome["token_splice"]["reconciled_tool_headers"] == 1
    assert "put_back_turns" not in outcome["token_splice"]


def test_real_resolver_r1_and_r2_anonymous_adoption_controls(monkeypatch):
    """Real `EngineSessionManager` regressions for R1 P1 and R2 P1:
    1. R1 P1: anonymous text request sharing >4,096 tokens (>25%) resolves to live named A via
       `common_prefix_reuse` and refuses drifted tool-header repair.
    2. R2 P1: while named A is idle, anonymous B resolves to A and commits a different plan (and
       visible preamble) with the same call and a drifted header. When A returns under its explicit
       `x-mtplx-session-id` header, IT3 refuses B's reasoning and preamble on the repaired turn and
       on newly reachable following turns.
    3. Explicit same-session A with matching reasoning & visible text reconciles cleanly, and
       unchanged-header anonymous reasoning substitution stays untouched."""
    from pathlib import Path

    from mtplx.engine_session import EngineSessionManager
    from tests.test_inkling_committed_turns import _tool_turn

    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    shared_prefix = (
        message("system", "System rules. " + ("x" * 2400))
        + message("user", "Inspect snake.py. " + ("y" * 2000))
    )
    assert len(shared_prefix) > 4096

    args = {"path": "snake.py"}
    res = message("tool", "ok", name="read")
    turn_a_canon = _tool_turn("read", args, header="read", reasoning="Plan A.\n", model=True)
    turn_a_drifted = _tool_turn("read", args, header="tools", reasoning="Plan A.\n", model=True)
    turn_b_drifted = _tool_turn("read", args, header="tools", reasoning="Plan B.\n", model=True)
    turn_b_preamble = _tool_turn(
        "read", args, header="tools", reasoning="Plan A.\n", text="Preamble B.", model=True
    )

    prompt_a_echo = shared_prefix + _tool_turn("read", args, reasoning="Plan A.\n") + res
    prompt_b_omitted = shared_prefix + _tool_turn("read", args, reasoning=None) + res
    assert len(prompt_b_omitted) < 6000 and len(shared_prefix) * 4 > len(prompt_b_omitted)

    # --- R1 P1: anonymous common_prefix_reuse refuses drifted header (omitted or echoed reasoning) ---
    mgr_r1 = EngineSessionManager()
    sa = mgr_r1.get_or_create("named-pi-a")
    assert sa.commit(prompt_ids=shared_prefix, generated_ids=turn_a_drifted, finish_reason="tool_calls").committed
    committed_a = list(sa.committed_token_ids)
    state_r1 = SimpleNamespace(
        args=SimpleNamespace(strip_assistant_reasoning_history=False),
        sessions=mgr_r1,
        runtime=SimpleNamespace(tokenizer=InklingTokenizer(), model_path=MODEL),
    )

    for anon_prompt in (prompt_b_omitted, prompt_a_echo):
        resolved_id, resolved_source = mgr_r1.resolve_session_id(
            headers={}, metadata={}, prompt_ids=anon_prompt
        )
        assert (resolved_id, resolved_source) == ("named-pi-a", "common_prefix_reuse")
        for sid, src in ((resolved_id, resolved_source), (None, None)):
            result, outcome = _gate(state_r1, anon_prompt, session_id=sid, session_source=src)
            assert result is None and outcome["applied"] is False
            assert outcome["token_splice"]["spans"] == 0
            assert outcome["token_splice"]["stopped"] == "tool_call_changed"
            assert outcome["token_splice"]["tool_call_mismatch"] == "header"
            assert "reconciled_tool_headers" not in outcome["token_splice"]
            assert "put_back_turns" not in outcome["token_splice"]

    # Explicit A with matching reasoning reconciles cleanly (zero put_back_turns).
    pi_headers = {"x-mtplx-session-id": "named-pi-a"}
    pi_id, pi_source = mgr_r1.resolve_session_id(headers=pi_headers, metadata={}, prompt_ids=prompt_a_echo)
    assert (pi_id, pi_source) == ("named-pi-a", "header.x-mtplx-session-id")
    for sid, src in ((pi_id, pi_source), (None, None)):
        result, outcome = _gate(state_r1, prompt_a_echo, headers=pi_headers, session_id=sid, session_source=src)
        assert result is not None and result[1] == committed_a + res
        assert outcome["applied"] is True and outcome["cp_spliced"] == len(committed_a)
        assert outcome["token_splice"]["reconciled_tool_headers"] == 1
        assert "put_back_turns" not in outcome["token_splice"]

    # Explicit A with omitted reasoning refuses (never substitutes through header drift).
    res_omit, out_omit = _gate(state_r1, prompt_b_omitted, headers=pi_headers, session_id=pi_id, session_source=pi_source)
    assert res_omit is None and out_omit["token_splice"]["stopped"] == "reasoning_changed"

    # --- R2 P1: named A idle -> anonymous B resolves to A & commits different plan + drifted header -> A returns ---
    mgr_r2 = EngineSessionManager()
    sa2 = mgr_r2.get_or_create("named-pi-a")
    assert sa2.commit(prompt_ids=shared_prefix, generated_ids=turn_a_canon, finish_reason="tool_calls").committed
    # While A is idle, anonymous B sends the same 5,000-token prefix and adopts A.
    b_sid, b_src = mgr_r2.resolve_session_id(headers={}, metadata={}, prompt_ids=shared_prefix)
    assert (b_sid, b_src) == ("named-pi-a", "common_prefix_reuse")
    with mgr_r2.generation_slot(mgr_r2.get_or_create(b_sid), source=b_src) as acquired_b:
        assert acquired_b.session_id == "named-pi-a"
        assert acquired_b.commit(
            prompt_ids=shared_prefix, generated_ids=turn_b_drifted, finish_reason="tool_calls"
        ).committed

    state_r2 = SimpleNamespace(
        args=SimpleNamespace(strip_assistant_reasoning_history=False),
        sessions=mgr_r2,
        runtime=SimpleNamespace(tokenizer=InklingTokenizer(), model_path=MODEL),
    )
    a_ret_sid, a_ret_src = mgr_r2.resolve_session_id(
        headers=pi_headers, metadata={}, prompt_ids=prompt_a_echo
    )
    assert (a_ret_sid, a_ret_src) == ("named-pi-a", "header.x-mtplx-session-id")
    for ret_prompt in (prompt_a_echo, prompt_b_omitted):
        res_r2, out_r2 = _gate(
            state_r2, ret_prompt, headers=pi_headers, session_id=a_ret_sid, session_source=a_ret_src
        )
        assert res_r2 is None and out_r2["applied"] is False
        assert out_r2["token_splice"]["spans"] == 0
        assert out_r2["token_splice"]["stopped"] == "reasoning_changed"
        assert "reconciled_tool_headers" not in out_r2["token_splice"]
        assert "put_back_turns" not in out_r2["token_splice"]

    # R2 P1 preamble variant: B commits matching reasoning + extra visible preamble + drifted header.
    with mgr_r2.generation_slot(mgr_r2.get_or_create(b_sid), source=b_src) as acquired_b:
        assert acquired_b.commit(
            prompt_ids=shared_prefix, generated_ids=turn_b_preamble, finish_reason="tool_calls"
        ).committed
    res_pre, out_pre = _gate(
        state_r2,
        prompt_a_echo,
        headers=pi_headers,
        session_id=a_ret_sid,
        session_source=a_ret_src,
        strip_tool_call_preamble_text=True,
    )
    assert res_pre is None and out_pre["applied"] is False
    assert out_pre["token_splice"]["stopped"] == "text_changed"
    assert "reconciled_tool_headers" not in out_pre["token_splice"]

    # --- Vanilla unchanged: matching-header anonymous reasoning substitution still works ---
    mgr_clean = EngineSessionManager()
    sc = mgr_clean.get_or_create("anon-c")
    assert sc.commit(prompt_ids=shared_prefix, generated_ids=turn_a_canon, finish_reason="tool_calls").committed
    cid, csrc = mgr_clean.resolve_session_id(headers={}, metadata={}, prompt_ids=prompt_b_omitted)
    assert (cid, csrc) == ("anon-c", "common_prefix_reuse")
    state_clean = SimpleNamespace(
        args=SimpleNamespace(strip_assistant_reasoning_history=False),
        sessions=mgr_clean,
        runtime=SimpleNamespace(tokenizer=InklingTokenizer(), model_path=MODEL),
    )
    result_c, outcome_c = _gate(state_clean, prompt_b_omitted, session_id=cid, session_source=csrc)
    assert result_c is not None and result_c[1] == list(sc.committed_token_ids) + res
    assert outcome_c["applied"] is True and outcome_c["token_splice"]["put_back_turns"] == 1
    assert "reconciled_tool_headers" not in outcome_c["token_splice"]

    # Source pin: chat_completions forwards resolved_session_source into the gate.
    src_text = (Path(__file__).resolve().parents[1] / "mtplx/server/openai.py").read_text()
    canon_at = src_text.index("_canonicalized = _maybe_canonicalize_committed_reasoning(")
    call_window = src_text[canon_at : canon_at + 1200]
    assert "session_id=resolved_session_id," in call_window
    assert "session_source=resolved_session_source," in call_window


def test_the_stream_the_walk_carries_furthest_wins_over_the_longest_shared_prefix(monkeypatch):
    """Another conversation wrote the same file with a different last line, in the encoder's own
    split: it shares the resent prompt further than the true one (whose own split differs at the
    call's first key), but its call is not the one sent."""
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    changed = dict(FILE, content=FILE["content"] + "<!-- v2 -->\n")
    decoy = PREFIX + answer(model=False, args=changed)
    assert oa.common_prefix_len(RESENT, decoy) > oa.common_prefix_len(RESENT, BANKED)
    result, outcome = _gate(_state([decoy, BANKED]), RESENT)
    assert result is not None and result[1] == BANKED + RESULT
    assert outcome["committed_source"] == "bank_prefix" and outcome["committed_len"] == len(BANKED)


def test_a_first_request_never_probes_the_bank(monkeypatch):
    """No finished answer in the history: nothing a stored stream could stand for."""
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    calls: list = []
    result, outcome = _gate(_state([BANKED], calls=calls), PREFIX)
    assert result is None and outcome is None and calls == []
    assert protocol.answer_floor(PREFIX, InklingTokenizer()) is None
    # An answer still open (no closing marker) is not a finished one either.
    assert protocol.answer_floor(PREFIX + [protocol.dialect(InklingTokenizer()).model], InklingTokenizer()) is None
    assert protocol.answer_floor(RESENT, InklingTokenizer()) == len(PREFIX) + 1


def test_a_history_no_stored_stream_shares_stays_inert(monkeypatch):
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    calls: list = []
    elsewhere = message("system", "You are a coding agent.") + message("user", "Write a poem.") + answer(model=True)
    result, outcome = _gate(_state([elsewhere], calls=calls), RESENT)
    assert result is None and outcome is None  # no stream: inert, no receipt, as before
    assert calls == [len(PREFIX) + 1]


def test_a_conversation_the_registry_holds_never_probes_by_prefix(monkeypatch):
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    calls: list = []
    result, outcome = _gate(_state([BANKED], calls=calls, registry=BANKED), RESENT)
    assert result is not None and "committed_source" not in outcome and calls == []


def test_thinking_off_splices_strictly_too(monkeypatch):
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    result, outcome = _gate(_state([BANKED]), RESENT, thinking=False)
    assert result is not None and result[1] == BANKED + RESULT
    assert outcome["committed_source"] == "bank_prefix" and outcome["declined"] == "thinking_disabled"


def test_other_families_never_probe_by_prefix(monkeypatch):
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    calls: list = []
    plain = SimpleNamespace(decode=InklingTokenizer().decode)  # no inkling_protocol
    result, outcome = _gate(_state([BANKED], tokenizer=plain, calls=calls), RESENT)
    assert result is None and outcome is None and calls == []


def test_the_bank_ranks_every_conversations_streams_by_shared_prefix(tmp_path):
    cold = SessionBankColdTier(base_dir=tmp_path / "bank", mode="on", min_prefix_tokens=2)
    try:
        bank = _bank(cold)
        base = list(range(1, 30))
        _put(bank, base + [50], "s1")                  # shares 30
        _put(bank, base + [50, 51, 52], "anon-1")      # shares 32
        _put(bank, base[:10], "s3")                    # shorter than the floor
        _put(bank, base + [60, 61], "s4")              # shares 29
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()
        prompt = base + [50, 51, 52, 53, 99]
        saved = cold.shared_streams(prompt, model_path=str(MODEL), min_shared=20)  # asked now: the writer saves the next one too
        _put(bank, base + [50, 51, 52, 53], "anon-2")  # RAM only, shares 33
        streams = bank.shared_streams(prompt, model_path=str(MODEL), min_shared=20)
        assert streams == [tuple(base + tail) for tail in ([50, 51, 52, 53], [50, 51, 52], [50], [60, 61])]
        assert bank.shared_streams(prompt, model_path=str(MODEL), min_shared=31) == streams[:2]
        assert bank.shared_streams(prompt, model_path=str(MODEL), min_shared=20, limit=1) == streams[:1]
        assert saved == streams[1:]
        assert cold.shared_streams(prompt, model_path="models/other", min_shared=20) == []
        assert bank.shared_streams(prompt[:15], model_path=str(MODEL), min_shared=20) == []
    finally:
        cold.close()


def test_the_real_template_marks_where_the_first_answer_starts():
    """With the pack's own tokenizer and template: a first request has no floor (the template ends
    it with the user's message; the model writes the answer's header itself), and the next
    request's floor is one past that header, the first token the model wrote."""
    import json

    import pytest

    from tests.test_inkling_committed_turns import PACK

    if not (PACK / "tokenizer.json").is_file():
        pytest.skip("needs the Inkling pack's tokenizer")
    from mtplx.runtime import _load_tokenizer_resilient

    tok = _load_tokenizer_resilient(PACK, json.loads((PACK / "config.json").read_text()))
    tok.inkling_protocol = True
    tools = [{"type": "function", "function": {"name": "write", "description": "Write a file",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}}]
    call = {"id": "c1", "type": "function", "function": {"name": "write", "arguments": json.dumps(FILE)}}
    turn = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Make the game."}]
    before = protocol.encode(tok, turn, tools=tools, effort="xhigh", thinking=True, strip_reasoning=False,
                             add_generation_prompt=True)
    history = turn + [{"role": "assistant", "content": None, "reasoning_content": "Write it.", "tool_calls": [call]},
                      {"role": "tool", "content": "Wrote it.", "tool_call_id": "c1"}]
    after = protocol.encode(tok, history, tools=tools, effort="xhigh", thinking=True, strip_reasoning=False,
                            add_generation_prompt=True)
    model = tok.convert_tokens_to_ids("<|message_model|>")
    assert protocol.answer_floor(before, tok) is None
    floor = protocol.answer_floor(after, tok)
    assert after[: len(before)] == before and floor == len(before) + 1 and after[floor - 1] == model


def test_real_tokenizer_r2_r1_same_session_aliases_and_following_turn_controls(monkeypatch):
    """Real Inkling tokenizer + chat_template.jinja + real EngineSessionManager verification:
    proves same-session header aliases, R2 negative (anonymous adoption then explicit return),
    newly reachable following-turn strictness, body-alias/case-change refusals, and R1 controls."""
    import json

    import pytest

    from mtplx.engine_session import EngineSessionManager
    from mtplx.runtime import _load_tokenizer_resilient
    from tests.test_inkling_committed_turns import PACK

    if not (PACK / "tokenizer.json").is_file():
        pytest.skip("needs the Inkling pack's tokenizer")

    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    tok = _load_tokenizer_resilient(PACK, json.loads((PACK / "config.json").read_text()))
    tok.inkling_protocol = True
    words = protocol.dialect(tok)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run shell command",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
            },
        },
    ]
    tc_read = {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path":"a.py"}'}}
    tc_bash = {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}
    pad = " ".join(f"rule_{i:04d}" for i in range(1800))
    base = [{"role": "system", "content": pad}, {"role": "user", "content": "Inspect a.py."}]

    def enc_msgs(msgs):
        return protocol.encode(
            tok, msgs, tools=tools, effort="xhigh", thinking=True, strip_reasoning=False, add_generation_prompt=True
        )

    prefix_ids = enc_msgs(base)
    assert len(prefix_ids) > 4096

    def drift_header(turn_ids, new_header):
        tool_pos = turn_ids.index(words.tool_json)
        model_pos = max(i for i in range(tool_pos) if turn_ids[i] == words.model)
        return (
            turn_ids[: model_pos + 1]
            + tok.encode(new_header, add_special_tokens=False)
            + turn_ids[tool_pos:]
        )

    a_turn_full = enc_msgs(
        base
        + [
            {"role": "assistant", "content": None, "reasoning_content": "Plan A.", "tool_calls": [tc_read]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
    )
    a_end = a_turn_full.index(words.turn_end) + 1
    a_canon_committed = a_turn_full[:a_end]

    b_turn_full = enc_msgs(
        base
        + [
            {"role": "assistant", "content": None, "reasoning_content": "Plan B.", "tool_calls": [tc_read]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
    )
    b_end = b_turn_full.index(words.turn_end) + 1
    b_drifted_committed = drift_header(b_turn_full[:b_end], "tools")

    # 1. R2 negative on real tokenizer + real EngineSessionManager:
    #    Named A commits -> idle -> anonymous B adopts A & commits Plan B + drifted header -> A returns.
    mgr = EngineSessionManager()
    sa = mgr.get_or_create("pi-a")
    assert sa.commit(
        prompt_ids=prefix_ids, generated_ids=a_canon_committed[len(prefix_ids):], finish_reason="tool_calls"
    ).committed
    b_sid, b_src = mgr.resolve_session_id(headers={}, metadata={}, prompt_ids=prefix_ids)
    assert (b_sid, b_src) == ("pi-a", "common_prefix_reuse")
    with mgr.generation_slot(mgr.get_or_create(b_sid), source=b_src) as acquired:
        assert acquired.session_id == "pi-a"
        assert acquired.commit(
            prompt_ids=prefix_ids, generated_ids=b_drifted_committed[len(prefix_ids):], finish_reason="tool_calls"
        ).committed

    state = SimpleNamespace(
        args=SimpleNamespace(strip_assistant_reasoning_history=False),
        sessions=mgr,
        runtime=SimpleNamespace(tokenizer=tok, model_path=PACK),
    )
    pi_headers = {"x-mtplx-session-id": "pi-a"}
    a_sid, a_src = mgr.resolve_session_id(headers=pi_headers, metadata={}, prompt_ids=a_turn_full)
    assert (a_sid, a_src) == ("pi-a", "header.x-mtplx-session-id")
    res_r2, out_r2 = _gate(state, a_turn_full, headers=pi_headers, session_id=a_sid, session_source=a_src)
    assert res_r2 is None and out_r2["applied"] is False
    assert out_r2["token_splice"]["stopped"] == "reasoning_changed"
    assert "reconciled_tool_headers" not in out_r2["token_splice"]
    assert "put_back_turns" not in out_r2["token_splice"]

    # 2. Same-session header-only aliases reconcile when reasoning & visible match verbatim,
    #    while non-MTPLX session aliases and anonymous common_prefix_reuse refuse.
    for hdr_alias in ("tools", "edit", ""):
        a_drifted = drift_header(a_canon_committed, hdr_alias)
        mgr_same = EngineSessionManager()
        s_same = mgr_same.get_or_create("pi-a")
        assert s_same.commit(
            prompt_ids=prefix_ids, generated_ids=a_drifted[len(prefix_ids):], finish_reason="tool_calls"
        ).committed
        st_same = SimpleNamespace(
            args=SimpleNamespace(strip_assistant_reasoning_history=False),
            sessions=mgr_same,
            runtime=SimpleNamespace(tokenizer=tok, model_path=PACK),
        )
        res_ok, out_ok = _gate(st_same, a_turn_full, headers=pi_headers)
        assert res_ok is not None and res_ok[1] == a_drifted + a_turn_full[a_end:]
        assert out_ok["token_splice"]["reconciled_tool_headers"] == 1
        assert "put_back_turns" not in out_ok["token_splice"]

        # R1 anonymous common_prefix_reuse refuses.
        res_anon, out_anon = _gate(st_same, a_turn_full, headers={})
        assert res_anon is None and out_anon["token_splice"]["tool_call_mismatch"] == "header"

        # Non-MTPLX session header alias (x-session-id) refuses.
        res_alias_hdr, out_alias_hdr = _gate(st_same, a_turn_full, headers={"x-session-id": "pi-a"})
        assert res_alias_hdr is None and out_alias_hdr["token_splice"]["tool_call_mismatch"] == "header"

    # 3. Body alias (shell -> bash) still refuses with mismatch="name" on real tokenizer.
    bash_sent = enc_msgs(
        base
        + [
            {"role": "assistant", "content": None, "reasoning_content": "Run.", "tool_calls": [tc_bash]},
            {"role": "tool", "tool_call_id": "c2", "content": "ok"},
        ]
    )
    bash_end = bash_sent.index(words.turn_end) + 1
    bash_turn = bash_sent[:bash_end]
    tool_pos = bash_turn.index(words.tool_json)
    body_text = tok.decode(bash_turn[tool_pos + 1 : bash_end - 2]).replace('"bash"', '"shell"', 1)
    shell_banked = (
        bash_turn[: tool_pos + 1]
        + tok.encode(body_text, add_special_tokens=False)
        + bash_turn[bash_end - 2 :]
    )
    _, rec_body_alias = protocol.splice_committed(
        bash_sent, shell_banked, tok, substitute_reasoning=True, reconcile_tool_headers=True
    )
    assert rec_body_alias["spans"] == 0 and rec_body_alias["tool_call_mismatch"] == "name"

    # 4. Newly reachable following turn after Turn 1 header repair refuses omitted reasoning on real tokenizer.
    two_turn_banked = enc_msgs(
        base
        + [
            {"role": "assistant", "content": None, "reasoning_content": "Plan 1.", "tool_calls": [tc_read]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {"role": "assistant", "content": None, "reasoning_content": "Plan 2B.", "tool_calls": [tc_bash]},
        ]
    )
    t1_end = two_turn_banked.index(words.turn_end) + 1
    two_turn_end = two_turn_banked.index(words.turn_end, t1_end) + 1
    two_turn_drifted = drift_header(two_turn_banked[:t1_end], "tools") + two_turn_banked[t1_end:two_turn_end]
    two_turn_sent = enc_msgs(
        base
        + [
            {"role": "assistant", "content": None, "reasoning_content": "Plan 1.", "tool_calls": [tc_read]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {"role": "assistant", "content": None, "tool_calls": [tc_bash]},
            {"role": "tool", "tool_call_id": "c2", "content": "done"},
        ]
    )
    _, rec_follow = protocol.splice_committed(
        two_turn_sent, two_turn_drifted, tok, substitute_reasoning=True, reconcile_tool_headers=True
    )
    assert rec_follow["spans"] == 1 and rec_follow["reconciled_tool_headers"] == 1
    assert rec_follow["stopped"] == "reasoning_changed"
    assert "put_back_turns" not in rec_follow
