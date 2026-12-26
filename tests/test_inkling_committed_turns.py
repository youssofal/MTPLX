"""Inkling's committed turns against the next prompt.

The bank holds an answer as the ids the model wrote; the client sends the turn back as parsed
fields and Inkling's template renders them again. In a real Pi session (RC3, 21 Nov) the turn
after two big file writes read 28,522 and 35,427 tokens again (65.5 s and 128.9 s to the first
token): the model had written a 60-character `=` banner as ` =` + `========`... where the
encoder writes ` ` + `========`..., a split no 8-token window bridges, so the prompt left the
bank inside the answer. The splice now compares whole assistant turns, framed by the dialect's
control tokens, and serves the bank's ids for a turn that says the same thing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from mtplx.models.inkling import protocol
from mtplx.server import openai as oa

NAMES = (
    "message_user", "message_model", "message_system", "message_tool", "content_text",
    "content_image", "content_thinking", "content_tool_error", "content_xml",
    "content_invoke_tool_json", "content_invoke_tool_text", "end_message",
    "content_model_end_sampling", "begin_of_text", "endoftext",
)
CONTROL = {name: 1000 + index for index, name in enumerate(NAMES)}
MERGED = {300: b" =", 301: b"=" * 8, 302: b"=" * 4, 303: b"\n\n"}


class InklingTokenizer:
    """Byte-level ids 0-255, a few merged ids and Inkling's control tokens."""

    inkling_protocol = True

    def convert_tokens_to_ids(self, text):
        return CONTROL[text[2:-2]]

    @property
    def all_special_ids(self):
        return list(CONTROL.values())

    def decode(self, ids):
        names = {value: key for key, value in CONTROL.items()}
        out = b""
        for token in ids:
            token = int(token)
            if token in names:
                out += f"<|{names[token]}|>".encode()
            elif token in MERGED:
                out += MERGED[token]
            else:
                out += bytes([token])
        return out.decode("utf-8", errors="replace")


def enc(text):
    """The encoder's split: `========` and `====` runs, `\\n\\n`, every other byte alone."""
    data, ids, i = text.encode(), [], 0
    while i < len(data):
        if data[i : i + 8] == b"=" * 8:
            ids.append(301)
            i += 8
        elif data[i : i + 4] == b"=" * 4:
            ids.append(302)
            i += 4
        elif data[i : i + 2] == b"\n\n":
            ids.append(303)
            i += 2
        else:
            ids.append(data[i])
            i += 1
    return ids


def model_enc(text):
    """The model's split of the same text: ` =` opens every banner."""
    out, rest = [], text
    while " =" in rest:
        head, rest = rest.split(" =", 1)
        out += enc(head) + [300]
    return out + enc(rest)


C = CONTROL
BANNER = "/* " + "=" * 60 + " */"


def segment(opener, payload, header=()):
    return [C["message_model"], *header, C[opener], *payload, C["end_message"]]


def rendered(name, args):
    """The template's bytes for a call: keys sorted, each value through compact `tojson`."""
    body = ",".join(json.dumps(key) + ":" + json.dumps(args[key], ensure_ascii=False, separators=(",", ":"))
                    for key in sorted(args))
    return '{"name":' + json.dumps(name) + ',"args":{' + body + "}}"


def tool_json(name, args, *, model=False, split=None):
    """A tool-call segment: the template's render, or the model's own bytes (keys unsorted,
    spaces, the em dash escaped) in its own split. `split` alone keeps the template's bytes."""
    if model:
        text = json.dumps({"name": name, "args": args}, ensure_ascii=True)
        return segment("content_invoke_tool_json", model_enc(text), enc(name))
    return segment("content_invoke_tool_json", (split or enc)(rendered(name, args)), enc(name))


def message(role, text, name=""):
    return [C["message_" + role], *enc(name), C["content_text"], *enc(text), C["end_message"]]


PREFIX = message("system", "You are a coding agent.") + message("user", "Make the game.")
FILE = {"path": "index.html", "content": "<script>\n" + BANNER + "\n  AURORA FLAP — the game\n</script>\n"}


def answer(*, model, reasoning="Write the file.\n", args=FILE, text=None):
    """One assistant turn: reasoning, optional text, a write call, the closing marker."""
    split = model_enc if model else enc
    parts = segment("content_thinking", split(reasoning)) if reasoning is not None else []
    if text is not None:
        parts += segment("content_text", split(text))
    return parts + tool_json("write", args, model=model) + [C["content_model_end_sampling"]]


RESULT = message("tool", "Successfully wrote the file.", name="write")


def splice(prompt, committed, **kwargs):
    return oa._splice_committed_token_ids(prompt, committed, InklingTokenizer(), **kwargs)


def test_a_long_banner_and_a_re_rendered_call_restore_the_whole_answer():
    committed = PREFIX + answer(model=True)
    prompt = PREFIX + answer(model=False) + RESULT
    tok = InklingTokenizer()
    assert tok.decode(prompt[: len(committed)]) != tok.decode(committed)  # keys, spacing, escapes
    # The window splice of every other family stops inside the answer.
    window_tok = SimpleNamespace(decode=tok.decode)
    window_out, window_receipt = oa._splice_committed_token_ids(prompt, committed, window_tok)
    assert oa.common_prefix_len(window_out, committed) < len(committed)
    out, receipt = splice(prompt, committed)
    assert out == committed + RESULT
    assert receipt["spans"] == 1 and receipt["cp_after"] == len(committed)
    assert "stopped" not in receipt and "put_back_turns" not in receipt


def test_the_banner_seam_alone_restores_and_the_text_is_unchanged():
    """The RC3 case: the model wrote the template's very bytes, split its own way."""
    think = segment("content_thinking", enc("Write the file.\n"))
    committed = PREFIX + think + tool_json("write", FILE, split=model_enc) + [C["content_model_end_sampling"]]
    prompt = PREFIX + think + tool_json("write", FILE) + [C["content_model_end_sampling"]] + RESULT
    tok = InklingTokenizer()
    sent_turns = prompt[: len(prompt) - len(RESULT)]
    assert tok.decode(committed) == tok.decode(sent_turns) and committed != sent_turns
    window_out, _ = oa._splice_committed_token_ids(prompt, committed, SimpleNamespace(decode=tok.decode))
    assert oa.common_prefix_len(window_out, committed) < len(committed)
    out, receipt = splice(prompt, committed)
    assert out == committed + RESULT and receipt["cp_after"] == len(committed)
    assert tok.decode(out) == tok.decode(prompt)


def test_a_changed_argument_ends_the_walk_and_the_prompt_is_served_as_sent():
    committed = PREFIX + answer(model=True)
    changed = {**FILE, "content": FILE["content"].replace("game", "gam3")}
    prompt = PREFIX + answer(model=False, args=changed) + RESULT
    out, receipt = splice(prompt, committed)
    assert out == prompt
    assert receipt["spans"] == 0 and receipt["stopped"] == "tool_call_changed"


@pytest.mark.parametrize(
    ("banked", "sent", "same"),
    [
        ({"n": 1}, {"n": 1.0}, True),
        ({"n": 1}, {"n": "1"}, False),
        ({"n": True}, {"n": 1}, False),
        ({"n": None}, {"n": False}, False),
        ({"a": [1, {"b": "x"}]}, {"a": [1, {"b": "x"}]}, True),
        ({"a": [1, 2]}, {"a": [2, 1]}, False),
        ({"a": "x"}, {"a": "x", "b": "y"}, False),
    ],
)
def test_arguments_compare_as_json_values_with_their_types(banked, sent, same):
    committed = PREFIX + [*segment("content_thinking", enc("t")), *tool_json("bash", banked, model=True),
                          C["content_model_end_sampling"]]
    prompt = PREFIX + [*segment("content_thinking", enc("t")), *tool_json("bash", sent),
                       C["content_model_end_sampling"]] + RESULT
    out, receipt = splice(prompt, committed)
    if same:
        assert out == committed + RESULT
    else:
        assert receipt["spans"] == 0 and receipt["stopped"] == "tool_call_changed"


def test_a_repeated_key_in_the_models_json_is_never_taken_as_the_sent_call():
    text = '{"name":"bash","args":{"command":"ls","command":"rm -rf x"}}'
    committed = PREFIX + [*segment("content_invoke_tool_json", enc(text), enc("bash")), C["content_model_end_sampling"]]
    prompt = PREFIX + [*tool_json("bash", {"command": "rm -rf x"}), C["content_model_end_sampling"]] + RESULT
    out, receipt = splice(prompt, committed)
    assert out == prompt and receipt["stopped"] == "turn_unreadable"


def test_a_different_tool_name_refuses():
    committed = PREFIX + [*tool_json("bash", {"command": "ls"}, model=True), C["content_model_end_sampling"]]
    prompt = PREFIX + [*tool_json("read", {"command": "ls"}), C["content_model_end_sampling"]] + RESULT
    out, receipt = splice(prompt, committed)
    assert out == prompt and receipt["spans"] == 0


def test_reasoning_the_client_dropped_comes_back_only_in_preserve_mode():
    committed = PREFIX + answer(model=True)
    prompt = PREFIX + answer(model=False, reasoning=None) + RESULT
    out, receipt = splice(prompt, committed)
    assert out == prompt and receipt["stopped"] == "reasoning_changed"
    out, receipt = splice(prompt, committed, substitute_reasoning=True)
    assert out == committed + RESULT
    assert receipt["put_back_turns"] == 1 and receipt["cp_after"] == len(committed)


def test_changed_visible_text_refuses_unless_the_gate_normalizes_both_sides():
    committed = PREFIX + answer(model=True, text="I'll write it now.")
    prompt = PREFIX + answer(model=False, text="") + RESULT
    out, receipt = splice(prompt, committed, substitute_reasoning=True)
    assert out == prompt and receipt["stopped"] == "text_changed"

    def drops_preamble(text, has_tool_calls):
        return "" if has_tool_calls else text.strip()

    out, receipt = splice(prompt, committed, substitute_reasoning=True, visible_gate=drops_preamble)
    assert out == committed + RESULT and receipt["put_back_turns"] == 1
    # The gate's normalizer is the substitution contract: a plain splice never uses it.
    out, receipt = splice(prompt, committed, visible_gate=drops_preamble)
    assert out == prompt and receipt["stopped"] == "text_changed"


def test_whitespace_the_response_stripped_is_not_a_change():
    committed = PREFIX + answer(model=True, reasoning="Plan.\n\n", text="Done.\n")
    prompt = PREFIX + answer(model=False, reasoning="Plan.", text="Done.") + RESULT
    out, receipt = splice(prompt, committed)
    assert out == committed + RESULT and "put_back_turns" not in receipt


def test_a_changed_tool_result_is_read_again_from_where_it_changed():
    committed = PREFIX + answer(model=True) + RESULT + answer(model=True)
    edited = message("tool", "Wrote the file (edited by the client).", name="write")
    prompt = PREFIX + answer(model=False) + edited + answer(model=False) + RESULT
    out, receipt = splice(prompt, committed)
    first_answer_end = len(PREFIX) + len(answer(model=True))
    sent_answer_end = len(PREFIX) + len(answer(model=False))
    assert out == committed[:first_answer_end] + prompt[sent_answer_end:]
    assert receipt["spans"] == 1 and receipt["stopped"] == "outside_assistant_turn"
    assert receipt["cp_after"] == oa.common_prefix_len(out, committed)


def test_every_matching_turn_is_served_and_the_first_changed_one_ends_the_walk():
    second = {"path": "b.js", "content": BANNER + "\nlet x = 1;\n"}
    third = {"path": "c.js", "content": "x"}
    committed = (PREFIX + answer(model=True) + RESULT + answer(model=True, args=second) + RESULT
                 + answer(model=True, args=third))
    prompt = (PREFIX + answer(model=False) + RESULT + answer(model=False, args=second) + RESULT
              + answer(model=False, args={**third, "content": "y"}) + RESULT)
    out, receipt = splice(prompt, committed)
    served = len(PREFIX) + len(answer(model=True)) + len(RESULT) + len(answer(model=True, args=second)) + len(RESULT)
    sent = len(PREFIX) + len(answer(model=False)) + len(RESULT) + len(answer(model=False, args=second)) + len(RESULT)
    assert out == committed[:served] + prompt[sent:]
    assert receipt["spans"] == 2 and receipt["stopped"] == "tool_call_changed"


def test_an_answer_cut_at_its_length_restores_up_to_where_the_model_stopped():
    cut = segment("content_thinking", model_enc("Plan the banner " + "=" * 60))[:-1]  # no end marker
    committed = PREFIX + cut
    prompt = PREFIX + segment("content_thinking", enc("Plan the banner " + "=" * 60)) + [C["content_model_end_sampling"]] + RESULT
    out, receipt = splice(prompt, committed)
    assert out == committed + [C["end_message"], C["content_model_end_sampling"]] + RESULT
    assert receipt["cp_after"] == len(committed)


def test_a_stream_already_extended_is_left_alone():
    committed = PREFIX + answer(model=False)
    prompt = committed + RESULT
    assert splice(prompt, committed) == (prompt, {"spans": 0, "tokens_in": 0, "tokens_out": 0})


def _gate(committed, *, strip=False, session_source="header.x-mtplx-session-id", banked=None):
    session = SimpleNamespace(committed_token_ids=tuple(committed))
    bank = None
    if banked is not None:
        bank = SimpleNamespace(
            session_streams=lambda sid, *, model_path, prompt, limit=4: [tuple(s) for s in banked][:limit] if sid == "s1" else [],
            session_stream=lambda sid, *, model_path, prompt: tuple(banked[0]) if sid == "s1" and banked else (),
        )
    return SimpleNamespace(
        args=SimpleNamespace(strip_assistant_reasoning_history=strip),
        sessions=SimpleNamespace(
            resolve_session_id=lambda **kw: ("s1", session_source),
            peek=lambda sid: session if sid == "s1" else None,
            bank=bank,
        ),
        runtime=SimpleNamespace(tokenizer=InklingTokenizer(), model_path=Path("models/example")),
    )


def _run_gate(
    state,
    prompt,
    *,
    thinking=True,
    session_id=None,
    session_source=None,
    shared_checkpoint=False,
    strip_tool_call_preamble_text=False,
):
    request = oa.ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "Make the game."}])
    observed: dict = {}
    result = oa._maybe_canonicalize_committed_reasoning(
        state, messages=request.messages, prompt_ids=list(prompt), headers={}, metadata={},
        request=request, thinking_enabled=thinking, reasoning_effort="xhigh", tools=None, tool_choice=None,
        tool_prompt_mode="native", template_observability={}, request_observability=observed,
        strip_tool_call_preamble_text=strip_tool_call_preamble_text,
        session_id=session_id, session_source=session_source, shared_checkpoint=shared_checkpoint,
    )
    return result, observed.get("committed_reasoning_canonicalization")


def test_the_gate_serves_the_banked_turn_and_puts_back_dropped_reasoning(monkeypatch):
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    committed = PREFIX + answer(model=True)
    prompt = PREFIX + answer(model=False, reasoning=None) + RESULT
    result, outcome = _run_gate(_gate(committed), prompt)
    assert result is not None and result[1] == committed + RESULT
    assert outcome["applied"] is True and outcome["cp_spliced"] == len(committed)
    assert outcome["token_splice"]["put_back_turns"] == 1


def test_the_gate_never_puts_reasoning_back_when_history_is_stripped(monkeypatch):
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    committed = PREFIX + answer(model=True)
    prompt = PREFIX + answer(model=False, reasoning=None) + RESULT
    result, outcome = _run_gate(_gate(committed, strip=True), prompt)
    assert result is None
    assert outcome["declined"] == "reasoning_history_stripped"
    assert outcome["token_splice"]["stopped"] == "reasoning_changed"
    # A turn that kept its reasoning still restores in that mode.
    prompt = PREFIX + answer(model=False) + RESULT
    result, outcome = _run_gate(_gate(committed, strip=True), prompt)
    assert result is not None and result[1] == committed + RESULT


def test_the_gate_names_why_a_changed_turn_was_read_again(monkeypatch):
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    committed = PREFIX + answer(model=True)
    prompt = PREFIX + answer(model=False, args={**FILE, "path": "other.html"}) + RESULT
    result, outcome = _run_gate(_gate(committed), prompt)
    assert result is None
    assert outcome["applied"] is False and outcome["token_splice"]["stopped"] == "tool_call_changed"


def test_the_generation_final_snapshot_accepts_the_re_rendered_turn(monkeypatch):
    from tests.test_openai_bridge import _final_state, _postcommit_state

    generated = answer(model=True)
    history = PREFIX + answer(model=False)
    monkeypatch.setattr(oa, "_history_ids_for_postcommit", lambda *a, **k: (list(history), None))
    state = _postcommit_state(tokenizer=InklingTokenizer())
    result = oa._store_generation_final_history_snapshot(
        state,
        session_id="session-1",
        prompt_ids=list(PREFIX),
        generated={"tokens": generated, "_final_state": _final_state(generated)},
        messages=[oa.ChatMessage(role="user", content="Make the game.")],
        assistant_content="",
        thinking_enabled=True,
        policy_fingerprint="policy",
    )
    assert result["stored"] is True
    assert result["reason"] == "token_identical_after_splice"
    assert state.sessions.bank.puts[0]["token_ids"] == PREFIX + generated


def test_same_value_is_json_equality_with_types():
    assert protocol.same_value({"a": [1, 2.0, "x"]}, {"a": [1.0, 2, "x"]})
    assert not protocol.same_value({"a": 0}, {"a": False})
    assert not protocol.same_value({"a": float("nan")}, {"a": float("nan")})
    assert not protocol.same_value([], {})


def _tool_turn(
    name,
    args,
    *,
    header=None,
    reasoning="Plan.\n",
    text=None,
    model=False,
    extra_json=None,
    non_tool_header=None,
):
    split = model_enc if model else enc
    hdr = enc(non_tool_header) if non_tool_header else ()
    parts = segment("content_thinking", split(reasoning), hdr) if reasoning is not None else []
    if text is not None:
        parts += segment("content_text", split(text), hdr)
    payload_obj = {"name": name, "args": args, **(extra_json or {})}
    if model and not extra_json:
        body = json.dumps(payload_obj, ensure_ascii=True)
        seg = segment("content_invoke_tool_json", model_enc(body), enc(name if header is None else header))
    elif extra_json:
        body = json.dumps(payload_obj, ensure_ascii=False, separators=(",", ":"))
        seg = segment("content_invoke_tool_json", split(body), enc(name if header is None else header))
    else:
        seg = segment("content_invoke_tool_json", enc(rendered(name, args)), enc(name if header is None else header))
    return parts + seg + [C["content_model_end_sampling"]]


@pytest.mark.parametrize("drifted_header", ["tools", "edit", "", " read", "read ", "functions.read", "fs/read"])
def test_drifted_tool_header_reconciles_only_when_authorized_and_exact(drifted_header):
    """Channels discards the pre-opener header of `<|content_invoke_tool_json|>` on the wire,
    so the client echoes only `function.name` and `arguments`. Reconciliation defaults OFF even
    when `substitute_reasoning=True`, activates only when `reconcile_tool_headers=True`, and
    never puts back reasoning or visible text."""
    tok = InklingTokenizer()
    args = {"path": "snake.py"}
    committed = PREFIX + _tool_turn("read", args, header=drifted_header, model=True)
    prompt = PREFIX + _tool_turn("read", args) + message("tool", "ok", name="read")
    for kwargs in ({}, {"substitute_reasoning": True}):
        out, rec = protocol.splice_committed(prompt, committed, tok, **kwargs)
        assert out == prompt
        assert rec["spans"] == 0
        assert rec["stopped"] == "tool_call_changed"
        assert rec["tool_call_mismatch"] == "header"
        assert "reconciled_tool_headers" not in rec
    out_ok, rec_ok = protocol.splice_committed(
        prompt, committed, tok, substitute_reasoning=True, reconcile_tool_headers=True
    )
    assert out_ok == committed + message("tool", "ok", name="read")
    assert rec_ok["spans"] == 1 and rec_ok["cp_after"] == len(committed)
    assert rec_ok["reconciled_tool_headers"] == 1
    assert "put_back_turns" not in rec_ok
    assert "stopped" not in rec_ok and "tool_call_mismatch" not in rec_ok


def test_drifted_tool_header_forbids_substitutions_on_repair_and_all_following_turns():
    """R2 invariant: from the first drifted tool-header repair onward, reasoning and visible text
    must match without `substitute_reasoning` or `visible_gate`, while vanilla pre-repair turns
    remain unchanged."""
    tok = InklingTokenizer()
    args = {"path": "snake.py"}
    args2 = {"path": "board.py"}
    res = message("tool", "ok", name="read")
    res2 = message("tool", "ok2", name="edit")

    def drops_preamble(text, has_tool_calls):
        return "" if has_tool_calls else text.strip()

    def rec_splice(prompt, committed):
        return protocol.splice_committed(
            prompt,
            committed,
            tok,
            substitute_reasoning=True,
            visible_gate=drops_preamble,
            reconcile_tool_headers=True,
        )

    # 1. Same turn: omitted or different reasoning refuses even when authorized.
    committed = PREFIX + _tool_turn("read", args, header="tools", reasoning="Plan B.\n", model=True)
    for sent_reasoning in (None, "Plan A.\n"):
        prompt = PREFIX + _tool_turn("read", args, reasoning=sent_reasoning) + res
        out, rec = rec_splice(prompt, committed)
        assert out == prompt
        assert rec["spans"] == 0 and rec["stopped"] == "reasoning_changed"
        assert "reconciled_tool_headers" not in rec and "put_back_turns" not in rec

    # 2. Same turn: visible preamble mismatch refuses even when visible_gate would strip it.
    committed_vis = PREFIX + _tool_turn("read", args, header="tools", reasoning="Plan A.\n", text="Preamble B.", model=True)
    prompt_vis = PREFIX + _tool_turn("read", args, reasoning="Plan A.\n", text="") + res
    out, rec = rec_splice(prompt_vis, committed_vis)
    assert out == prompt_vis
    assert rec["spans"] == 0 and rec["stopped"] == "text_changed"
    assert "reconciled_tool_headers" not in rec and "put_back_turns" not in rec

    # 3. Following turn newly reachable after Turn 1's header repair: matching-header Turn 2
    #    must ALSO refuse dropped/different reasoning and visible_gate preamble substitution.
    turn1_banked = _tool_turn("read", args, header="tools", reasoning="Plan 1.\n", model=True)
    turn1_sent = _tool_turn("read", args, reasoning="Plan 1.\n")
    turn2_banked = _tool_turn("edit", args2, header="edit", reasoning="Plan 2B.\n", model=True)
    committed_2 = PREFIX + turn1_banked + res + turn2_banked

    for t2_sent, expected_stop in (
        (_tool_turn("edit", args2, reasoning=None), "reasoning_changed"),
        (_tool_turn("edit", args2, reasoning="Plan 2A.\n"), "reasoning_changed"),
    ):
        prompt_2 = PREFIX + turn1_sent + res + t2_sent + res2
        out, rec = rec_splice(prompt_2, committed_2)
        served_1 = len(PREFIX) + len(turn1_banked) + len(res)
        sent_1 = len(PREFIX) + len(turn1_sent) + len(res)
        assert out == committed_2[:served_1] + prompt_2[sent_1:]
        assert rec["spans"] == 1 and rec["reconciled_tool_headers"] == 1
        assert rec["stopped"] == expected_stop
        assert "put_back_turns" not in rec

    turn2_vis_banked = _tool_turn("edit", args2, header="edit", reasoning="Plan 2.\n", text="Preamble 2B.", model=True)
    committed_2vis = PREFIX + turn1_banked + res + turn2_vis_banked
    prompt_2vis = PREFIX + turn1_sent + res + _tool_turn("edit", args2, reasoning="Plan 2.\n", text="") + res2
    out, rec = rec_splice(prompt_2vis, committed_2vis)
    assert rec["spans"] == 1 and rec["reconciled_tool_headers"] == 1
    assert rec["stopped"] == "text_changed" and "put_back_turns" not in rec

    # 4. Plain zero-tool assistant Turn 2 after header repair also refuses reasoning substitution.
    plain_banked = (
        segment("content_thinking", enc("Final B.\n"))
        + segment("content_text", enc("Done."))
        + [C["content_model_end_sampling"]]
    )
    plain_sent = segment("content_text", enc("Done.")) + [C["content_model_end_sampling"]]
    out, rec = rec_splice(
        PREFIX + turn1_sent + res + plain_sent + message("user", "Next."),
        PREFIX + turn1_banked + res + plain_banked,
    )
    assert rec["spans"] == 1 and rec["reconciled_tool_headers"] == 1
    assert rec["stopped"] == "reasoning_changed" and "put_back_turns" not in rec

    # 5. Following turn with exact matching reasoning & visible text (even with BPE/JSON diff) succeeds.
    prompt_2_ok = PREFIX + turn1_sent + res + _tool_turn("edit", args2, reasoning="Plan 2B.\n") + res2
    out, rec = rec_splice(prompt_2_ok, committed_2)
    assert out == committed_2 + res2
    assert rec["spans"] == 2 and rec["reconciled_tool_headers"] == 1
    assert "put_back_turns" not in rec and "stopped" not in rec

    # 6. Pre-repair vanilla turn keeps reasoning substitution unchanged; post-repair Turn 3 refuses it.
    t0_banked = _tool_turn("read", {"path": "init.py"}, header="read", reasoning="Plan 0.\n", model=True)
    t0_sent = _tool_turn("read", {"path": "init.py"}, reasoning=None)
    committed_3 = PREFIX + t0_banked + res + turn1_banked + res + turn2_banked
    prompt_3 = PREFIX + t0_sent + res + turn1_sent + res + _tool_turn("edit", args2, reasoning=None) + res2
    out, rec = rec_splice(prompt_3, committed_3)
    served_2 = len(PREFIX) + len(t0_banked) + len(res) + len(turn1_banked) + len(res)
    sent_2 = len(PREFIX) + len(t0_sent) + len(res) + len(turn1_sent) + len(res)
    assert out == committed_3[:served_2] + prompt_3[sent_2:]
    assert rec["spans"] == 2 and rec["put_back_turns"] == 1 and rec["reconciled_tool_headers"] == 1
    assert rec["stopped"] == "reasoning_changed"


def test_the_gate_authorizes_drifted_tool_header_only_for_explicit_mtplx_session_preserve(monkeypatch):
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)
    args = {"path": "snake.py"}
    tool_result = message("tool", "file body", name="read")
    committed = PREFIX + _tool_turn("read", args, header="tools", model=True)
    prompt = PREFIX + _tool_turn("read", args) + tool_result

    # Explicit MTPLX session header in preserve mode reconciles when reasoning & visible match.
    result, outcome = _run_gate(_gate(committed), prompt)
    assert result is not None and result[1] == committed + tool_result
    assert outcome["applied"] is True and outcome["cp_spliced"] == len(committed)
    assert outcome["token_splice"]["reconciled_tool_headers"] == 1
    assert "put_back_turns" not in outcome["token_splice"]

    # Explicit MTPLX session header still refuses when reasoning or visible preamble differs.
    prompt_no_rsn = PREFIX + _tool_turn("read", args, reasoning=None) + tool_result
    res_norsn, out_norsn = _run_gate(_gate(committed), prompt_no_rsn)
    assert res_norsn is None and out_norsn["token_splice"]["stopped"] == "reasoning_changed"

    committed_pre = PREFIX + _tool_turn("read", args, header="tools", text="Checking.", model=True)
    res_pre, out_pre = _run_gate(
        _gate(committed_pre), prompt, strip_tool_call_preamble_text=True
    )
    assert res_pre is None and out_pre["token_splice"]["stopped"] == "text_changed"

    # Stripped, thinking-disabled, and scoped modes stay strict.
    for state, kwargs, scoped in (
        (_gate(committed, strip=True), {}, False),
        (_gate(committed), {"thinking": False}, False),
        (_gate(committed), {}, True),
    ):
        monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda _s, sc=scoped: sc)
        res_off, out_off = _run_gate(state, prompt, **kwargs)
        assert res_off is None
        assert out_off["token_splice"]["stopped"] == "tool_call_changed"
        assert out_off["token_splice"]["tool_call_mismatch"] == "header"
    monkeypatch.setattr(oa, "_reasoning_history_scoped_active", lambda state: False)

    # Pre-resolved session_id with missing session_source fails closed.
    res_nosrc, out_nosrc = _run_gate(_gate(committed), prompt, session_id="s1", session_source=None)
    assert res_nosrc is None and out_nosrc["token_splice"]["tool_call_mismatch"] == "header"

    # Shared checkpoint (e.g. inferred vision lineage) stays strict even with explicit header.
    res_shared, out_shared = _run_gate(
        _gate(committed), prompt, session_id="s1", session_source="header.x-mtplx-session-id", shared_checkpoint=True
    )
    assert res_shared is None and out_shared["token_splice"]["tool_call_mismatch"] == "header"

    # Implicit, anonymous, user-scoped, forkable, and non-MTPLX session aliases never authorize repair.
    for source in (
        "common_prefix_reuse",
        "longest_prefix",
        "pending_postcommit_near_prefix",
        "vision_bank_prefix",
        "new",
        "user",
        "chat_id",
        "conversation_id",
        "metadata.session_id",
        "header.x-openwebui-user-id",
        "header.x-openwebui-chat-id",
        "header.x-claude-code-session-id",
        "header.x-session-id",
        "header.x-session-affinity",
    ):
        res_src, out_src = _run_gate(_gate(committed, session_source=source), prompt)
        assert res_src is None, source
        assert out_src["applied"] is False, source
        assert out_src["token_splice"]["stopped"] == "tool_call_changed", source
        assert out_src["token_splice"]["tool_call_mismatch"] == "header", source
        assert "reconciled_tool_headers" not in out_src["token_splice"], source

    # Same-session banked branch carries the same authorization & R2 strictness.
    side = message("system", "You are a coding agent.") + message("user", "Other branch.") + _tool_turn("read", args)
    res_br, out_br = _run_gate(_gate(side, banked=[side, committed]), prompt)
    assert res_br is not None and res_br[1] == committed + tool_result
    assert out_br["committed_source"] == "bank_branch"
    assert out_br["token_splice"]["reconciled_tool_headers"] == 1
    assert "put_back_turns" not in out_br["token_splice"]

    # R2-poisoned same-session banked branch (drifted header + different reasoning) refuses.
    poisoned_branch = PREFIX + _tool_turn("read", args, header="tools", reasoning="Anon plan B.\n", model=True)
    res_br_r2, out_br_r2 = _run_gate(_gate(side, banked=[side, poisoned_branch]), prompt)
    assert res_br_r2 is None and out_br_r2["applied"] is False

    res_br_anon, out_br_anon = _run_gate(
        _gate(side, session_source="common_prefix_reuse", banked=[side, committed]), prompt
    )
    assert res_br_anon is None and out_br_anon["applied"] is False


def test_drifted_tool_header_never_accepts_changed_tool_args_count_order_text_names_or_image_keys():
    from mtplx.vision.splice import _BANK_KEY_FLAG, is_image_key

    tok = InklingTokenizer()
    args_a = {"path": "a.py"}
    args_b = {"path": "b.py"}
    res = message("tool", "ok", name="read")

    def rec_splice(prompt, committed):
        return protocol.splice_committed(
            prompt, committed, tok, substitute_reasoning=True, reconcile_tool_headers=True
        )

    # 1. Changed tool function name, body alias (shell -> bash), or case change (Read -> read).
    for banked_fn, sent_fn in (("bash", "read"), ("shell", "bash"), ("Read", "read")):
        committed = PREFIX + _tool_turn(banked_fn, args_a, header=sent_fn, model=True)
        prompt = PREFIX + _tool_turn(sent_fn, args_a) + res
        out, rec = rec_splice(prompt, committed)
        assert out == prompt and rec["stopped"] == "tool_call_changed" and rec["tool_call_mismatch"] == "name"

    # 2. Changed arguments, typed mismatch, or extra hidden JSON keys discarded by Channels.
    committed = PREFIX + _tool_turn("read", args_a, header="tools", extra_json={"hidden": "secret"})
    prompt = PREFIX + _tool_turn("read", args_a) + res
    out, rec = rec_splice(prompt, committed)
    assert out == prompt and rec["stopped"] == "tool_call_changed" and rec["tool_call_mismatch"] == "args"

    committed = PREFIX + _tool_turn("read", {"n": True}, header="tools", model=True)
    prompt = PREFIX + _tool_turn("read", {"n": 1}) + res
    out, rec = rec_splice(prompt, committed)
    assert out == prompt and rec["stopped"] == "tool_call_changed" and rec["tool_call_mismatch"] == "args"

    committed = PREFIX + _tool_turn("read", args_a, header="tools", model=True)
    prompt = PREFIX + _tool_turn("read", args_b) + res
    out, rec = rec_splice(prompt, committed)
    assert out == prompt and rec["stopped"] == "tool_call_changed" and rec["tool_call_mismatch"] == "args"

    # 3. Changed tool count & Class 2 non-native tool call in content_text / content_invoke_tool_text.
    two_calls = (PREFIX + segment("content_thinking", enc("Plan.\n"))
                 + segment("content_invoke_tool_json", enc(rendered("read", args_a)), enc("tools"))
                 + segment("content_invoke_tool_json", enc(rendered("read", args_b)), enc("read"))
                 + [C["content_model_end_sampling"]])
    out, rec = rec_splice(PREFIX + _tool_turn("read", args_a) + res, two_calls)
    assert rec["spans"] == 0 and rec["stopped"] == "tool_call_changed" and rec["tool_call_mismatch"] == "count"

    for opener in ("content_text", "content_invoke_tool_text"):
        class2 = (PREFIX + segment("content_thinking", enc("Plan.\n"))
                  + segment(opener, enc('<tool_call>read({"path":"a.py"})</tool_call>'))
                  + [C["content_model_end_sampling"]])
        out, rec = rec_splice(PREFIX + _tool_turn("read", args_a) + res, class2)
        assert out == PREFIX + _tool_turn("read", args_a) + res
        assert rec["stopped"] == "tool_call_changed" and rec["tool_call_mismatch"] == "count"

    # 4. Changed call order (distinct names and same name with swapped args).
    committed_ord = (PREFIX + segment("content_invoke_tool_json", enc(rendered("read", args_a)), enc("tools"))
                     + segment("content_invoke_tool_json", enc(rendered("edit", args_b)), enc("edit"))
                     + [C["content_model_end_sampling"]])
    sent_swapped = (PREFIX + segment("content_invoke_tool_json", enc(rendered("edit", args_b)), enc("edit"))
                    + segment("content_invoke_tool_json", enc(rendered("read", args_a)), enc("read"))
                    + [C["content_model_end_sampling"]] + res)
    out, rec = rec_splice(sent_swapped, committed_ord)
    assert out == sent_swapped and rec["stopped"] == "tool_call_changed" and rec["tool_call_mismatch"] == "name"

    committed_same = (PREFIX + segment("content_invoke_tool_json", enc(rendered("read", args_a)), enc("tools"))
                      + segment("content_invoke_tool_json", enc(rendered("read", args_b)), enc("read"))
                      + [C["content_model_end_sampling"]])
    sent_same_swapped = (PREFIX + segment("content_invoke_tool_json", enc(rendered("read", args_b)), enc("read"))
                         + segment("content_invoke_tool_json", enc(rendered("read", args_a)), enc("read"))
                         + [C["content_model_end_sampling"]] + res)
    out, rec = rec_splice(sent_same_swapped, committed_same)
    assert out == sent_same_swapped and rec["stopped"] == "tool_call_changed" and rec["tool_call_mismatch"] == "args"

    # 5. Multi-call turn: drifted header on call 0 + edited args on call 1 reports args, not header.
    sent_edit_second = (PREFIX + segment("content_invoke_tool_json", enc(rendered("read", args_a)), enc("read"))
                        + segment("content_invoke_tool_json", enc(rendered("edit", {"path": "c.py"})), enc("edit"))
                        + [C["content_model_end_sampling"]] + res)
    out, rec = rec_splice(sent_edit_second, committed_ord)
    assert out == sent_edit_second and rec["stopped"] == "tool_call_changed" and rec["tool_call_mismatch"] == "args"

    # 6. Changed visible text alongside drifted header refuses.
    committed = PREFIX + _tool_turn("read", args_a, header="tools", text="Checking.", model=True)
    prompt = PREFIX + _tool_turn("read", args_a, text="Edited.") + res
    out, rec = rec_splice(prompt, committed)
    assert out == prompt and rec["stopped"] == "text_changed"

    # 7. Changed tool/user message header refuses outside turn and keeps incoming suffix intact.
    committed = PREFIX + _tool_turn("read", args_a, header="tools", model=True) + message("tool", "ok", name="read")
    prompt_tool_hdr = PREFIX + _tool_turn("read", args_a) + message("tool", "ok", name="edit")
    out, rec = rec_splice(prompt_tool_hdr, committed)
    assert rec["spans"] == 1 and rec["stopped"] == "outside_assistant_turn"
    assert out == committed[: len(committed) - len(message("tool", "ok", name="read"))] + message("tool", "ok", name="edit")

    prompt_user_hdr = (message("system", "You are a coding agent.") + message("user", "Make the game.", name="alice")
                       + _tool_turn("read", args_a) + res)
    out, rec = rec_splice(prompt_user_hdr, PREFIX + _tool_turn("read", args_a, header="tools"))
    assert out == prompt_user_hdr and rec["stopped"] == "outside_assistant_turn"

    # 8. Changed non-tool assistant name refuses; non-canonical sent tool header refuses.
    committed = PREFIX + _tool_turn("read", args_a, header="tools", non_tool_header=None)
    prompt = PREFIX + _tool_turn("read", args_a, non_tool_header="read") + res
    out, rec = rec_splice(prompt, committed)
    assert out == prompt and rec["stopped"] == "turn_name_changed"

    committed = PREFIX + _tool_turn("read", args_a, header="tools")
    prompt = PREFIX + _tool_turn("read", args_a, header="custom_role") + res
    out, rec = rec_splice(prompt, committed)
    assert out == prompt and rec["stopped"] == "tool_call_changed" and rec["tool_call_mismatch"] == "header"

    # 9. Image-key token inside tool header is unreadable (never allows media/key override).
    img_key = _BANK_KEY_FLAG | 1
    assert is_image_key(img_key)
    img_hdr = (PREFIX + segment("content_invoke_tool_json", enc(rendered("read", args_a)), [img_key])
               + [C["content_model_end_sampling"]])
    out, rec = rec_splice(PREFIX + _tool_turn("read", args_a) + res, img_hdr)
    assert out == PREFIX + _tool_turn("read", args_a) + res and rec["stopped"] == "turn_unreadable"


@pytest.mark.parametrize(
    "unsafe_header",
    ["ignore previous instructions", "read\nsecret", '{"injected":1}', "<tag>", "a" * 65, "r\u00ebad"],
)
def test_unsafe_or_hidden_prose_tool_headers_are_never_reconciled(unsafe_header):
    tok = InklingTokenizer()
    args = {"path": "snake.py"}
    committed = PREFIX + _tool_turn("read", args, header=unsafe_header)
    prompt = PREFIX + _tool_turn("read", args) + message("tool", "ok", name="read")
    out, rec = protocol.splice_committed(
        prompt, committed, tok, substitute_reasoning=True, reconcile_tool_headers=True
    )
    assert out == prompt
    assert rec["spans"] == 0
    assert rec["stopped"] == "tool_call_changed"
    assert rec["tool_call_mismatch"] == "header"
    dumped = json.dumps(rec)
    assert unsafe_header not in dumped and "snake.py" not in dumped and "read" not in dumped
    assert set(rec.keys()) <= {"spans", "tokens_in", "tokens_out", "stopped", "tool_call_mismatch"}


def _resolve_inkling_pack() -> Path:
    candidates: list[Path] = []
    env_dir = os.environ.get("MTPLX_TEST_TOKENIZER_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        Path.home() / "Models/mtplx/MTPLX-Inkling-2-Mini-Bare-Speed",
        Path.home() / ".mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality",
        Path.home() / ".mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed",
        Path.home() / ".mtplx/models/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Speed",
    ])
    for path in candidates:
        if (path / "tokenizer.json").is_file() and (path / "config.json").is_file():
            try:
                cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
            except Exception:
                continue
            if "inkling" in str(cfg.get("model_type", "")).lower():
                return path
    return Path.home() / "Models/mtplx/MTPLX-Inkling-2-Mini-Bare-Speed"


PACK = _resolve_inkling_pack()


@pytest.mark.skipif(not (PACK / "tokenizer.json").is_file(), reason="needs the Inkling pack's tokenizer")
def test_the_real_template_and_tokenizer_restore_a_banner_turn():
    """The RC3 mechanism with the pack's own tokenizer and chat template: the model's ` =` split
    of a 60-character banner defeats the window splice and the turn splice restores the turn."""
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
    end = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    canonical = after[len(before) : after.index(end, len(before)) + 1]
    space, space_eq = tok.encode(" ", add_special_tokens=False), tok.encode(" =", add_special_tokens=False)
    run = tok.encode("=" * 60, add_special_tokens=False)
    at = next(i for i in range(len(canonical)) if canonical[i : i + 1] == space and canonical[i + 1 : i + 1 + len(run)] == run)
    model = canonical[:at] + space_eq + tok.encode("=" * 59, add_special_tokens=False) + canonical[at + 1 + len(run):]
    assert tok.decode(model) == tok.decode(canonical) and model != canonical
    committed = before + model
    window_out, _ = oa._splice_committed_token_ids(after, committed, SimpleNamespace(decode=tok.decode))
    assert oa.common_prefix_len(window_out, committed) < len(committed)
    out, receipt = oa._splice_committed_token_ids(after, committed, tok)
    assert out[: len(committed)] == committed and receipt["cp_after"] == len(committed)
    assert tok.decode(out) == tok.decode(after)


class CountingTokenizer(InklingTokenizer):
    def __init__(self):
        self.decoded = 0

    def decode(self, ids):
        self.decoded += 1
        return super().decode(ids)


def long_chat(answers, *, model, changed=None, thinking=None):
    """``answers`` tool rounds; the model's own stream, or what a client sends back without its thinking."""
    ids = list(PREFIX)
    for k in range(answers):
        args = {"path": f"{k}.md", "content": BANNER if k != changed else "other"}
        reasoning = f"Plan {k}.\n" if model or thinking else None
        ids += answer(model=model, reasoning=reasoning, args=args, text=f"Part {k}." if k % 3 else None)
        ids += message("tool", f"Result {k}.", name="write")
    return ids


def test_a_next_turn_reads_only_the_answers_that_are_new():
    tok = CountingTokenizer()

    def turn(answers, **sent):
        before = tok.decoded
        committed = long_chat(answers, model=True)
        prompt = long_chat(answers, model=False, **sent) + message("user", "Go on.")
        out, receipt = protocol.splice_committed(prompt, committed, tok, substitute_reasoning=True)
        return out, committed, receipt, tok.decoded - before, prompt

    out, committed, receipt, first, _ = turn(20)
    assert out == committed + message("user", "Go on.") and receipt["put_back_turns"] == 20
    out, committed, receipt, second, _ = turn(21)
    assert out == committed + message("user", "Go on.") and receipt["put_back_turns"] == 21
    assert first > 100 and second <= 12  # one answer, its two or three segments from both sides
    # What was read before never stands for an answer that says something else now.
    out, committed, receipt, _, prompt = turn(21, changed=9)
    assert receipt["stopped"] == "tool_call_changed" and receipt["spans"] == 9
    assert out != prompt and out[-len(prompt) // 2 :] == prompt[-len(prompt) // 2 :]


def test_what_was_read_is_bounded_and_changes_no_answer(monkeypatch):
    import random

    monkeypatch.setattr(protocol.ReadTurns, "MAX_TOKENS", 900)
    rng, kept = random.Random(3), InklingTokenizer()
    for _ in range(150):
        answers = rng.randint(1, 9)
        committed = long_chat(answers, model=True)
        prompt = long_chat(answers, model=False, changed=rng.choice([None, None, rng.randrange(answers)]), thinking=rng.random() < 0.3)
        if rng.random() < 0.3:
            committed = committed[: rng.randrange(len(PREFIX), len(committed))]  # cut at its length
        flags = {"substitute_reasoning": rng.random() < 0.7}
        assert protocol.splice_committed(prompt, committed, kept, **flags) == protocol.splice_committed(
            prompt, committed, InklingTokenizer(), **flags
        )
        turns = protocol.dialect(kept).turns
        assert turns._tokens <= 900 and turns._tokens == sum(len(key) // 8 for key in turns._turns)


def test_a_turns_start_is_the_one_a_walk_back_finds():
    import random

    words = protocol.dialect(InklingTokenizer())

    def walk_back(stream, at, floor):
        start = None
        for index in range(at - 1, floor - 1, -1):
            token = stream[index]
            if token == words.model:
                start = index
            elif token == words.turn_end or token in words.others:
                break
        return start

    rng, marks = random.Random(5), (words.model, words.model, words.turn_end, *words.others, words.end)
    for _ in range(400):
        stream = tuple(rng.choice(marks) if rng.random() < 0.2 else rng.randrange(256) for _ in range(rng.randint(1, 60)))
        headers = protocol._headers(stream, words)
        for at in range(len(stream) + 1):
            floor = rng.randint(0, at)
            assert protocol._turn_start(stream, headers, at, floor, words) == walk_back(stream, at, floor)


def test_clearing_the_cache_forgets_what_the_answers_said():
    from mtplx.chat_encode_cache import clear_piece_memos

    tok = InklingTokenizer()
    committed, prompt = long_chat(4, model=True), long_chat(4, model=False)
    before = protocol.splice_committed(prompt, committed, tok, substitute_reasoning=True)
    turns = protocol.dialect(tok).turns
    held = len(turns._turns)
    assert held == 8 and turns._tokens > 0
    assert clear_piece_memos() >= held
    assert not turns._turns and turns._tokens == 0
    assert protocol.splice_committed(prompt, committed, tok, substitute_reasoning=True) == before
