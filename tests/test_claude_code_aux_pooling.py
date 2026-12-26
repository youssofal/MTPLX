"""Claude Code mid-session preamble shift recovery and large auxiliary pooling.

Covers:
1. Mid-session model/effort switch shifting early preamble tokens (no
   permanent wedge off the named session when tools are active and streaming).
2. Subagents, toolless calls, non-streaming calls, and repeated-delimiter
   spoofs staying off the named conversation session.
3. Large (>= 4K) toolless or ``x-claude-code-request-class: auxiliary`` calls
   pooling onto one deterministic ``<sid>::aux`` slot instead of spawning
   per-call ``anon-*`` clones, while tiny (< 4K) side calls stay ephemeral.
4. Concurrent auxiliary calls forking cleanly instead of raising HTTP 409.
"""

from __future__ import annotations

import threading

import pytest

from mtplx import engine_session
from mtplx.engine_session import (
    _CLAUDE_CODE_AUX_POOL_MIN_TOKENS,
    _COMMON_PREFIX_REUSE_MIN_TOKENS,
    EngineSessionManager,
)

CLAUDE_CODE_SESSION = "e2617d79-cf1b-42df-b4fe-b8fa4d9d6168"
SUBAGENT = "a1adfaff0e8902c9e"
HEADERS = {"X-Claude-Code-Session-Id": CLAUDE_CODE_SESSION}
SOURCE = "header.x-claude-code-session-id"
AUX_SESSION = f"{CLAUDE_CODE_SESSION}::aux"
AUX_SOURCE = "claude_code_auxiliary"

CONVERSATION = list(range(1_000, 1_000 + 6_000))
SMALL_SIDE = list(range(50_000, 50_300))
LARGE_CLASSIFIER_A = list(range(60_000, 60_000 + 5_000))
LARGE_CLASSIFIER_B = list(range(70_000, 70_000 + 6_500))
LARGE_SUBAGENT = list(range(80_000, 80_000 + 5_500))


def _commit_turn(
    manager: EngineSessionManager,
    headers: dict[str, str],
    prompt: list[int],
    generated: list[int],
    *,
    diagnostic: dict | None = None,
    tools_active: bool | None = None,
    stream: bool | None = None,
    max_tokens: int | None = None,
    thinking_enabled: bool | None = None,
) -> tuple[str, str]:
    session_id, source = manager.resolve_session_id(
        headers=headers,
        prompt_ids=prompt,
        diagnostic_out=diagnostic,
        tools_active=tools_active,
        stream=stream,
        max_tokens=max_tokens,
        thinking_enabled=thinking_enabled,
    )
    session = manager.get_or_create(session_id)
    session.commit(prompt_ids=prompt, generated_ids=generated, finish_reason="tool_calls")
    return session_id, source


@pytest.mark.parametrize(
    "mutated",
    [
        # Effort token replaced at index 9 (same length).
        [*CONVERSATION[:9], 999_001, *CONVERSATION[10:]],
        # +1 token insertion at index 9 (every aligned 16-token chunk shifted by 1).
        [*CONVERSATION[:9], 999_001, *CONVERSATION[9:]],
        # -1 token deletion at index 9.
        [*CONVERSATION[:9], *CONVERSATION[10:]],
        # +8 token insertion at index 9.
        [*CONVERSATION[:9], *range(999_001, 999_009), *CONVERSATION[9:]],
        # -16 token deletion at index 9.
        [*CONVERSATION[:9], *CONVERSATION[25:]],
    ],
)
def test_mid_session_preamble_shift_keeps_named_session_and_supersedes_in_place(mutated):
    manager = EngineSessionManager()
    assert _commit_turn(
        manager, HEADERS, CONVERSATION, [7, 8, 9], tools_active=True, stream=True
    ) == (CLAUDE_CODE_SESSION, SOURCE)

    diag: dict = {}
    session_id, source = _commit_turn(
        manager,
        HEADERS,
        mutated,
        [10, 11],
        diagnostic=diag,
        tools_active=True,
        stream=True,
        max_tokens=16_384,
        thinking_enabled=True,
    )
    assert (session_id, source) == (CLAUDE_CODE_SESSION, SOURCE)
    assert "claude_code_side_request" not in diag

    # Follow-up turn now matches the superseded preamble exactly.
    follow_up = [*mutated, 10, 11, 4242, 4243]
    assert manager.resolve_session_id(
        headers=HEADERS, prompt_ids=follow_up, tools_active=True, stream=True
    ) == (CLAUDE_CODE_SESSION, SOURCE)


def test_mid_session_preamble_shift_also_allows_stream_none():
    manager = EngineSessionManager()
    _commit_turn(manager, HEADERS, CONVERSATION, [7, 8, 9])
    shifted = [*CONVERSATION[:9], 999_001, *CONVERSATION[9:]]
    assert manager.resolve_session_id(
        headers=HEADERS, prompt_ids=shifted, tools_active=True, stream=None
    ) == (CLAUDE_CODE_SESSION, SOURCE)


def test_shifted_preamble_does_not_bypass_toolless_or_nonstream_side_requests():
    manager = EngineSessionManager()
    _commit_turn(manager, HEADERS, CONVERSATION, [7, 8, 9])
    shifted = [*CONVERSATION[:9], 999_001, *CONVERSATION[9:]]

    # Toolless side request: must stay classified as side request and pool to ::aux.
    diag_toolless: dict = {}
    sid, src = manager.resolve_session_id(
        headers=HEADERS,
        prompt_ids=shifted,
        diagnostic_out=diag_toolless,
        tools_active=False,
        stream=True,
    )
    assert (sid, src) == (AUX_SESSION, AUX_SOURCE)
    assert diag_toolless["claude_code_side_request"] == {
        "named_session_id": CLAUDE_CODE_SESSION,
        "reason": "prompt_does_not_share_the_conversation_prefix",
        "ephemeral": False,
        "pooled_auxiliary": True,
    }

    # Non-streaming request (even with tools_active=True): must stay a side request.
    diag_nonstream: dict = {}
    sid_ns, src_ns = manager.resolve_session_id(
        headers=HEADERS,
        prompt_ids=shifted,
        diagnostic_out=diag_nonstream,
        tools_active=True,
        stream=False,
    )
    assert sid_ns != CLAUDE_CODE_SESSION
    assert src_ns == "new"
    assert diag_nonstream["claude_code_side_request"] == {
        "named_session_id": CLAUDE_CODE_SESSION,
        "reason": "prompt_does_not_share_the_conversation_prefix",
        "ephemeral": False,
    }


def test_unheadered_subagent_with_different_system_prompt_stays_off_main_and_aux():
    manager = EngineSessionManager()
    _commit_turn(manager, HEADERS, CONVERSATION, [7, 8, 9])

    # Completely disjoint subagent system prompt.
    diag: dict = {}
    sid, src = _commit_turn(
        manager,
        HEADERS,
        LARGE_SUBAGENT,
        [21, 22],
        diagnostic=diag,
        tools_active=True,
        stream=True,
    )
    assert sid not in {CLAUDE_CODE_SESSION, AUX_SESSION}
    assert src == "new"
    assert diag["claude_code_side_request"] == {
        "named_session_id": CLAUDE_CODE_SESSION,
        "reason": "prompt_does_not_share_the_conversation_prefix",
        "ephemeral": False,
    }
    # Subagent follow-up resolves to its own session via prefix match, never parent or ::aux.
    follow_up = [*LARGE_SUBAGENT, 21, 22, 999]
    sid2, src2 = manager.resolve_session_id(
        headers=HEADERS, prompt_ids=follow_up, tools_active=True, stream=True
    )
    assert sid2 == sid
    assert src2 == "longest_prefix"

    # Partial 30% overlap (< 75% threshold) also stays off the parent session.
    partial = [*range(90_000, 90_000 + 2_900), *CONVERSATION[2_900:]]
    sid_partial, _ = manager.resolve_session_id(
        headers=HEADERS, prompt_ids=partial, tools_active=True, stream=True
    )
    assert sid_partial not in {CLAUDE_CODE_SESSION, AUX_SESSION}


def test_subagent_sharing_3072_tool_tokens_with_different_instructions_is_rejected():
    """Astra #3 regression: an unheadered Claude Code subagent sharing 3,072
    identical tool-schema tokens inside [:4096] (75% of the preamble span) but
    opening with different system instructions and carrying different history
    must NEVER hijack the parent's named session ID."""
    shared_tools = list(range(20_000, 20_000 + 3_072))
    parent_system = list(range(10_000, 10_000 + 1_024))
    subagent_system = list(range(30_000, 30_000 + 1_024))

    for parent_history in (
        list(range(40_000, 40_000 + 1_904)),  # 6,000 total (< 8,192)
        list(range(40_000, 40_000 + 6_000)),  # 10,096 total (>= 8,192 multi-turn)
    ):
        manager = EngineSessionManager()
        parent_prompt = [*parent_system, *shared_tools, *parent_history]
        assert _commit_turn(
            manager, HEADERS, parent_prompt, [7, 8, 9], tools_active=True, stream=True
        ) == (CLAUDE_CODE_SESSION, SOURCE)
        parent_stream_before = manager.peek(CLAUDE_CODE_SESSION).committed_token_ids

        subagent_prompt = [
            *subagent_system,
            *shared_tools,
            *range(55_000, 55_000 + 2_000),
        ]
        diag: dict = {}
        sid, src = manager.resolve_session_id(
            headers=HEADERS,
            prompt_ids=subagent_prompt,
            diagnostic_out=diag,
            tools_active=True,
            stream=True,
        )
        assert sid not in {CLAUDE_CODE_SESSION, AUX_SESSION}
        assert src == "new"
        assert diag["claude_code_side_request"] == {
            "named_session_id": CLAUDE_CODE_SESSION,
            "reason": "prompt_does_not_share_the_conversation_prefix",
            "ephemeral": False,
        }
        assert manager.peek(CLAUDE_CODE_SESSION).committed_token_ids == parent_stream_before


def test_subagent_sharing_head_and_tools_but_disjoint_history_rejected_on_multiturn_parent():
    """Even if a subagent shares both the opening 512 instruction tokens AND
    3,072 preamble tokens (>= 75%) of a multi-turn (>= 8,192-token) parent,
    disjoint post-preamble conversation history fails body continuity."""
    shared_head = list(range(10_000, 10_000 + 512))
    parent_mid = list(range(15_000, 15_000 + 512))
    subagent_mid = list(range(35_000, 35_000 + 512))
    shared_tools = list(range(20_000, 20_000 + 3_072))
    parent_body = list(range(40_000, 40_000 + 8_000))  # total 12,096 >= 8,192
    subagent_body = list(range(80_000, 80_000 + 4_000))

    manager = EngineSessionManager()
    parent_prompt = [*shared_head, *parent_mid, *shared_tools, *parent_body]
    assert _commit_turn(
        manager, HEADERS, parent_prompt, [7, 8, 9], tools_active=True, stream=True
    ) == (CLAUDE_CODE_SESSION, SOURCE)

    subagent_prompt = [*shared_head, *subagent_mid, *shared_tools, *subagent_body]
    diag: dict = {}
    sid, src = manager.resolve_session_id(
        headers=HEADERS,
        prompt_ids=subagent_prompt,
        diagnostic_out=diag,
        tools_active=True,
        stream=True,
    )
    assert sid not in {CLAUDE_CODE_SESSION, AUX_SESSION}
    assert src == "new"
    assert diag["claude_code_side_request"]["reason"] == (
        "prompt_does_not_share_the_conversation_prefix"
    )


def test_multiturn_conversation_recovers_named_session_after_effort_switch_and_system_reminder():
    """A real multi-turn conversation (>= 8,192 tokens) after a token-9
    model/effort switch plus a <system-reminder> insertion inside the preamble
    still passes head, preamble, and body continuity checks and recovers
    header.x-claude-code-session-id."""
    manager = EngineSessionManager()
    multiturn = list(range(1_000, 1_000 + 12_000))
    assert _commit_turn(
        manager, HEADERS, multiturn, [7, 8, 9], tools_active=True, stream=True
    ) == (CLAUDE_CODE_SESSION, SOURCE)

    # Token-9 effort switch + 160-token <system-reminder> reorganized at offset 120
    # + new user turn appended at the end of the conversation body.
    reminder = list(range(900_000, 900_160))
    resumed = [
        *multiturn[:9],
        999_001,
        *multiturn[10:120],
        *reminder,
        *multiturn[120:],
        7,
        8,
        9,
        *range(950_000, 950_200),
    ]
    diag: dict = {}
    sid, src = manager.resolve_session_id(
        headers=HEADERS,
        prompt_ids=resumed,
        diagnostic_out=diag,
        tools_active=True,
        stream=True,
        max_tokens=16_384,
        thinking_enabled=True,
    )
    assert (sid, src) == (CLAUDE_CODE_SESSION, SOURCE)
    assert "claude_code_side_request" not in diag


def test_repeated_delimiter_padding_cannot_spoof_shifted_preamble_overlap():
    manager = EngineSessionManager()
    padded_conversation = [*([42] * 150), *CONVERSATION]
    _commit_turn(manager, HEADERS, padded_conversation, [7, 8, 9])

    spoof = [42] * (_COMMON_PREFIX_REUSE_MIN_TOKENS + 500)
    diag: dict = {}
    sid, src = manager.resolve_session_id(
        headers=HEADERS,
        prompt_ids=spoof,
        diagnostic_out=diag,
        tools_active=True,
        stream=True,
    )
    assert sid != CLAUDE_CODE_SESSION
    assert src == "new"
    assert diag["claude_code_side_request"]["reason"] == (
        "prompt_does_not_share_the_conversation_prefix"
    )


def test_large_toolless_classifier_calls_pool_into_one_reusable_aux_slot():
    manager = EngineSessionManager()
    _commit_turn(manager, HEADERS, CONVERSATION, [7, 8, 9], tools_active=True, stream=True)
    main_stream = manager.peek(CLAUDE_CODE_SESSION).committed_token_ids

    # Repeated large toolless classifier calls all hit `<sid>::aux`.
    for idx, prompt in enumerate((LARGE_CLASSIFIER_A, LARGE_CLASSIFIER_B, [*LARGE_CLASSIFIER_A, 1])):
        diag: dict = {}
        sid, src = _commit_turn(
            manager,
            HEADERS,
            prompt,
            [100 + idx],
            diagnostic=diag,
            tools_active=False,
            stream=False,
        )
        assert (sid, src) == (AUX_SESSION, AUX_SOURCE)
        assert diag["claude_code_side_request"] == {
            "named_session_id": CLAUDE_CODE_SESSION,
            "reason": "prompt_does_not_share_the_conversation_prefix",
            "ephemeral": False,
            "pooled_auxiliary": True,
        }

    # Only main + one pooled ::aux session exist; zero anon-* clones minted.
    assert set(manager._sessions.keys()) == {CLAUDE_CODE_SESSION, AUX_SESSION}
    assert manager.peek(CLAUDE_CODE_SESSION).committed_token_ids == main_stream


def test_explicit_request_class_auxiliary_pools_large_and_marks_tiny_ephemeral():
    manager = EngineSessionManager()
    aux_headers = {**HEADERS, "X-Claude-Code-Request-Class": "auxiliary"}

    # Even before the main session exists, large explicit auxiliary pools to ::aux
    # regardless of tools_active.
    diag_large: dict = {}
    sid, src = manager.resolve_session_id(
        headers=aux_headers,
        prompt_ids=LARGE_CLASSIFIER_A,
        diagnostic_out=diag_large,
        tools_active=True,
        stream=True,
    )
    assert (sid, src) == (AUX_SESSION, AUX_SOURCE)
    assert diag_large["claude_code_side_request"] == {
        "named_session_id": CLAUDE_CODE_SESSION,
        "reason": "request_class_auxiliary",
        "ephemeral": False,
        "pooled_auxiliary": True,
    }

    # Tiny explicit auxiliary (< 4096 tokens) stays ephemeral and falls through.
    diag_small: dict = {}
    sid_small, src_small = manager.resolve_session_id(
        headers=aux_headers,
        prompt_ids=SMALL_SIDE,
        diagnostic_out=diag_small,
        tools_active=False,
        stream=False,
    )
    assert sid_small not in {CLAUDE_CODE_SESSION, AUX_SESSION}
    assert src_small == "new"
    assert diag_small["claude_code_side_request"] == {
        "named_session_id": CLAUDE_CODE_SESSION,
        "reason": "request_class_auxiliary",
        "ephemeral": True,
    }


def test_subagent_large_auxiliary_pools_under_subagent_aux_slot():
    manager = EngineSessionManager()
    headers = {
        **HEADERS,
        "X-Claude-Code-Agent-Id": SUBAGENT,
        "X-Claude-Code-Request-Class": "auxiliary",
    }
    expected_subagent = f"{CLAUDE_CODE_SESSION}:agent:{SUBAGENT}"
    diag: dict = {}
    sid, src = manager.resolve_session_id(
        headers=headers,
        prompt_ids=LARGE_CLASSIFIER_A,
        diagnostic_out=diag,
    )
    assert (sid, src) == (f"{expected_subagent}::aux", AUX_SOURCE)
    assert diag["claude_code_side_request"]["named_session_id"] == expected_subagent
    assert diag["claude_code_side_request"]["pooled_auxiliary"] is True


def test_tiny_side_requests_without_request_class_are_marked_ephemeral():
    manager = EngineSessionManager()
    _commit_turn(manager, HEADERS, CONVERSATION, [7, 8, 9])

    # Boundary: 4095 tokens is still < _CLAUDE_CODE_AUX_POOL_MIN_TOKENS -> ephemeral.
    boundary_small = list(range(60_000, 60_000 + _CLAUDE_CODE_AUX_POOL_MIN_TOKENS - 1))
    diag: dict = {}
    sid, src = manager.resolve_session_id(
        headers=HEADERS,
        prompt_ids=boundary_small,
        diagnostic_out=diag,
        tools_active=False,
    )
    assert sid not in {CLAUDE_CODE_SESSION, AUX_SESSION}
    assert src == "new"
    assert diag["claude_code_side_request"] == {
        "named_session_id": CLAUDE_CODE_SESSION,
        "reason": "prompt_does_not_share_the_conversation_prefix",
        "ephemeral": True,
    }


def test_legacy_caller_without_tools_active_preserves_anon_fallthrough():
    manager = EngineSessionManager()
    _commit_turn(manager, HEADERS, CONVERSATION, [7, 8, 9])

    # Caller omits tools_active (None) and has no request_class header.
    diag: dict = {}
    sid, src = manager.resolve_session_id(
        headers=HEADERS,
        prompt_ids=LARGE_CLASSIFIER_A,
        diagnostic_out=diag,
    )
    assert sid not in {CLAUDE_CODE_SESSION, AUX_SESSION}
    assert src == "new"
    assert diag["claude_code_side_request"] == {
        "named_session_id": CLAUDE_CODE_SESSION,
        "reason": "prompt_does_not_share_the_conversation_prefix",
        "ephemeral": False,
    }


def test_busy_pooled_aux_slot_forks_for_parallel_calls_and_waits_when_cancelled(monkeypatch):
    manager = EngineSessionManager()
    aux = manager.get_or_create(AUX_SESSION)
    assert aux.try_begin_generation()
    try:
        with manager.generation_slot(aux, source=AUX_SOURCE) as acquired:
            assert acquired.session_id != AUX_SESSION
            assert acquired.session_id.startswith("anon-")
            assert acquired.in_flight
        assert not acquired.in_flight
    finally:
        aux.end_generation()

    monkeypatch.setattr(engine_session, "_cancelled_holder_handoff_wait_s", lambda: 0.05)
    holder_cancel = threading.Event()
    holder_cancel.set()
    assert aux.try_begin_generation(cancel_event=holder_cancel)
    waited: dict = {}
    try:
        with manager.generation_slot(aux, source=AUX_SOURCE, handoff_out=waited) as acquired:
            assert acquired is not aux
        assert waited["outcome"] == "timeout"
    finally:
        aux.end_generation()


def test_subagent_with_8192_shared_tool_schema_and_disjoint_messages_rejected():
    """Astra R2 #4: An 8,192-token shared tool schema extending past token 4,096
    must NOT count as conversation history and allow a subagent with disjoint
    messages to hijack its parent's named session ID."""
    manager = EngineSessionManager()
    headers = {"x-claude-code-session-id": "cc-parent-8k-tools"}

    # Parent: 512 preamble + 8,192 shared tool schema + 2,500 parent messages.
    preamble = list(range(10_000, 10_512))
    shared_tools = list(range(20_000, 28_192))
    parent_messages = list(range(50_000, 52_500))
    parent_prompt = preamble + shared_tools + parent_messages

    sid, src = manager.resolve_session_id(
        headers=headers,
        prompt_ids=parent_prompt,
        tools_active=True,
        stream=True,
    )
    assert sid == "cc-parent-8k-tools"
    assert src == "header.x-claude-code-session-id"
    manager.get_or_create(sid).committed_token_ids = tuple(parent_prompt)

    # Subagent: 1-token preamble tweak + SAME 8,192 tool schema + DISJOINT messages.
    subagent_preamble = preamble[:9] + [999_991] + preamble[10:]
    subagent_messages = list(range(80_000, 82_500))
    subagent_prompt = subagent_preamble + shared_tools + subagent_messages
    diag: dict = {}
    sub_sid, sub_src = manager.resolve_session_id(
        headers=headers,
        prompt_ids=subagent_prompt,
        diagnostic_out=diag,
        tools_active=True,
        stream=True,
    )
    assert sub_sid != "cc-parent-8k-tools"
    assert sub_src != "header.x-claude-code-session-id"
    assert diag["claude_code_side_request"]["reason"] == "prompt_does_not_share_the_conversation_prefix"

    # Real continuing parent after token-9 preamble shift (keeps parent tail messages).
    shifted_parent = subagent_preamble + shared_tools + parent_messages + list(range(90_000, 90_200))
    cont_diag: dict = {}
    cont_sid, cont_src = manager.resolve_session_id(
        headers=headers,
        prompt_ids=shifted_parent,
        diagnostic_out=cont_diag,
        tools_active=True,
        stream=True,
    )
    assert cont_sid == "cc-parent-8k-tools"
    assert cont_src == "header.x-claude-code-session-id"
    assert "claude_code_side_request" not in cont_diag

    # Astra R3 #1: Even with ONLY 512 unrelated message tokens after an 8,192-token
    # shared tool schema, a subagent must NOT hijack its parent's named session ID.
    short_parent_msgs = list(range(60_000, 60_512))
    manager.get_or_create("cc-parent-8k-short").committed_token_ids = tuple(
        preamble + shared_tools + short_parent_msgs
    )
    sub_short_msgs = list(range(70_000, 70_512))
    diag_short: dict = {}
    sub_sid2, sub_src2 = manager.resolve_session_id(
        headers={"x-claude-code-session-id": "cc-parent-8k-short"},
        prompt_ids=subagent_preamble + shared_tools + sub_short_msgs,
        diagnostic_out=diag_short,
        tools_active=True,
        stream=True,
    )
    assert sub_sid2 != "cc-parent-8k-short"
    assert sub_src2 != "header.x-claude-code-session-id"
    assert diag_short["claude_code_side_request"]["reason"] == "prompt_does_not_share_the_conversation_prefix"
