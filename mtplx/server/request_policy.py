"""Per-request policy resolution for the OpenAI/Anthropic serving endpoints.

One resolver owns the request "prologue" policy for /v1/chat/completions,
/v1/completions, and /v1/messages/count_tokens: tool policy, prompt
contracts, transcript canonicalization, thinking + reasoning effort,
generation mode and draft depth, client-control ownership, and sampler
resolution (including the OpenCode sampler/draft overrides and the
server-default fallback).

Contract notes:

- The observability envelope is pinned byte-for-byte by
  tests/test_request_observability_golden.py (13 client arms). Keys and
  values produced by ``RequestPolicy.as_observability`` are part of that
  contract; a drifted key is a behavior change, not a cosmetic one.
- Resolution ORDER is load-bearing: several steps raise HTTP 400 (invalid
  generation mode, out-of-range depth, non-finite sampler params) and the
  busy-background bypass raises :class:`BackgroundBusyBypass` before any
  further policy is resolved, so single-fault requests keep the same
  response they had when each endpoint carried its own copy.
- count_tokens deliberately keeps its historical shape: the REQUESTED
  toolset is encoded unfiltered and no prompt contracts are applied, so
  token counts stay identical to what that endpoint always returned.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any

from mtplx.constants import DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P
from mtplx.reasoning_effort import REASONING_EFFORT_LEVELS
from mtplx.sampling import SamplerConfig, client_controls, parse_client_controls


class BackgroundBusyBypass(Exception):
    """Background Open WebUI task admitted while foreground work is live.

    Raised at the exact point the busy check historically ran (right after
    transcript canonicalization, before thinking/effort/mode resolution) so
    a busy background request never reaches the later 400-raising steps.
    The endpoint converts this into the 503 bypass response.
    """


def _srv() -> Any:
    # The helpers this resolver orchestrates live in mtplx.server.openai,
    # which imports this module. Resolution is late-bound through the module
    # object so monkeypatched helpers (tests patch openai.<helper>) and the
    # runtime-import fallbacks in openai.py keep working.
    from mtplx.server import openai

    return openai


def _without_deferred_tools(
    tool_specs: list[dict[str, Any]], deferred_names: frozenset[str]
) -> list[dict[str, Any]]:
    """The tools the prompt's tool section renders: every declared tool but
    the ones the client loads on demand."""

    if not deferred_names:
        return tool_specs
    return [
        tool for tool in tool_specs if _srv()._tool_spec_name(tool) not in deferred_names
    ]


def _responses_reasoning_observability(
    metadata: dict[str, Any], effective_effort: str | None
) -> dict[str, Any]:
    """Report Responses effort only after loaded-family policy resolves it."""

    requested_raw = metadata.get("responses_reasoning_effort_requested")
    if requested_raw is None:
        return {}
    requested = str(requested_raw)
    if requested not in {"auto", *REASONING_EFFORT_LEVELS}:
        return {}
    downgraded = False
    if requested != "auto" and effective_effort != requested:
        if effective_effort not in REASONING_EFFORT_LEVELS:
            downgraded = True
        else:
            requested_rank = REASONING_EFFORT_LEVELS.index(requested)
            effective_rank = REASONING_EFFORT_LEVELS.index(effective_effort)
            downgraded = effective_rank < requested_rank
    return {
        "request_responses_reasoning_effort_requested": requested,
        "request_responses_reasoning_effort_effective": effective_effort,
        "request_responses_reasoning_effort_downgraded": downgraded,
    }


@dataclass(frozen=True)
class RequestPolicy:
    """Resolved per-request policy, immutable for the request's lifetime.

    Field names match the endpoint locals they feed so call sites can alias
    them 1:1. ``observability`` holds exactly the policy-owned entries the
    endpoints merge into ``request_observability``; endpoint-owned entries
    (session, vision, constraint, template) are not represented here.
    """

    endpoint: str

    # Tool policy.
    opencode_client: bool = False
    requested_tool_specs: list[dict[str, Any]] = field(default_factory=list)
    tool_specs: list[dict[str, Any]] = field(default_factory=list)
    tools_active: bool = False
    prompt_tool_specs: list[dict[str, Any]] | None = None
    agent_transcript_tools_active: bool = False
    postcommit_tool_specs: list[dict[str, Any]] | None = None

    # Prompt contracts.
    read_only_force_answer_contract_active: bool = False
    no_tools_contract_active: bool = False
    post_tool_answer_contract_active: bool = False
    pi_convergence_contract_active: bool = False
    opencode_simple_chat_contract_active: bool = False
    opencode_prompt_contract_profile: str | None = None
    transient_suffix_contract_active: bool = False
    backend_chat_policy_active: bool = False

    # Canonicalized transcript.
    messages_for_generation: list[Any] = field(default_factory=list)
    transcript_stats: Any | None = None
    raw_messages_for_postcommit: list[Any] = field(default_factory=list)
    read_only_inspection_request: bool = False
    tool_result_history_present: bool = False
    background: bool = False

    # Reasoning.
    thinking_enabled: bool = False
    reasoning_effort: str | None = None
    aime_visible_working: bool = False

    # Control ownership.
    client_controls_allowed: bool = True

    # Tool prompt rendering.
    tool_prompt_mode: str | None = None
    template_tool_prompt_mode: str | None = None
    tool_prompt_mode_resolution: dict[str, Any] = field(default_factory=dict)
    postcommit_tool_prompt_mode: str | None = None

    # Generation mode and draft depth.
    request_generation_mode: str | None = None
    request_depth: int | None = None
    effective_request_depth: int | None = None
    short_depth_policy: dict[str, Any] | None = None
    long_context_depth_policy: dict[str, Any] | None = None

    # Sampler resolution (server defaults already applied).
    sampler_temperature: float | None = None
    sampler_top_p: float | None = None
    sampler_top_k: int | None = None
    sampler_presence_penalty: float | None = None
    sampler_frequency_penalty: float | None = None
    # logit_bias / min_p / repetition_penalty, validated (SamplerConfig fields).
    sampler_client_controls: dict[str, Any] = field(default_factory=dict)
    request_draft_sampler: SamplerConfig | None = None

    # Policy-owned observability entries.
    observability: dict[str, Any] = field(default_factory=dict)

    def as_observability(self) -> dict[str, Any]:
        """Policy-owned ``request_observability`` entries, ready to merge."""
        return dict(self.observability)

    def with_prompt_tokens(
        self,
        state: Any,
        request: Any,
        *,
        headers: dict[str, str],
        metadata: dict[str, Any],
        prompt_tokens: int,
    ) -> "RequestPolicy":
        """Depth refinements that need the encoded prompt length.

        Chat encodes the prompt after policy resolution (the committed-
        reasoning canonicalization seam sits on the encode), so the
        short-context and long-context depth policies run as a second
        stage. ``request`` is threaded through because the short-context
        policy inspects the raw depth field on the request body.
        """
        srv = _srv()
        request_depth, short_depth_policy = srv._opencode_short_context_depth_policy(
            request,
            headers=headers,
            metadata=metadata,
            generation_mode=self.request_generation_mode,
            request_depth=self.request_depth,
            prompt_tokens=prompt_tokens,
        )
        effective_request_depth, long_context_depth_policy = (
            srv._long_context_mtp_depth_policy_for_request(
                state,
                generation_mode=self.request_generation_mode,
                request_depth=request_depth,
                prompt_tokens=prompt_tokens,
            )
        )
        observability = dict(self.observability)
        observability["request_effective_mtp_depth"] = int(effective_request_depth)
        observability["long_context_mtp_depth_policy"] = long_context_depth_policy
        observability["opencode_short_context_depth_policy"] = short_depth_policy
        return replace(
            self,
            request_depth=request_depth,
            effective_request_depth=effective_request_depth,
            short_depth_policy=short_depth_policy,
            long_context_depth_policy=long_context_depth_policy,
            observability=observability,
        )


#: Codex threads whose tools are remembered (``_codex_turn``).
CODEX_THREADS_KEPT = 64


def _codex_turn(headers: dict[str, str]) -> tuple[str, str]:
    """The thread and the kind (``turn``, ``compaction``, ...) of a Codex request, as Codex says them; empty for others."""
    try:
        told = json.loads(headers.get("x-codex-turn-metadata") or "{}")
        return str(told.get("thread_id") or ""), str(told.get("request_kind") or "")
    except (ValueError, AttributeError):
        return "", ""


def _never_a_tool_call(state: Any) -> dict[str, Any]:
    """The sampling control that keeps an answer from opening a tool call; {} where the model has no single word for it."""
    tokenizer = getattr(getattr(state, "runtime", None), "tokenizer", None)
    find, name = getattr(tokenizer, "convert_tokens_to_ids", None), getattr(tokenizer, "convert_ids_to_tokens", None)
    token = find("<tool_call>") if callable(find) and callable(name) else None
    if not isinstance(token, int) or name(token) != "<tool_call>":
        return {}
    return {"logit_bias": ((token, -100.0),)}


#: Samplers other servers know and this one does not have, each with the value that switches it off.
_FOREIGN_SAMPLERS = {
    "typical_p": 1, "tfs": 1, "tfs_z": 1, "top_a": 0, "mirostat": 0, "mirostat_mode": 0, "dry_multiplier": 0,
    "xtc_probability": 0, "dynatemp_range": 0, "smoothing_factor": 0, "epsilon_cutoff": 0, "eta_cutoff": 0,
}


#: The sampler settings a request may carry beside ``temperature``, ``top_p`` and ``top_k``, by every name that is read.
SAMPLER_FIELDS = frozenset({
    "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "repeat_penalty", "logit_bias", "seed", "n", "best_of",
    *_FOREIGN_SAMPLERS,
})


def _refuse_more_answers(request: Any) -> None:
    """One request, one answer: ``n`` or ``best_of`` above 1 is a 400, not one answer passed off as several."""
    from fastapi import HTTPException

    for name in ("n", "best_of"):
        value = getattr(request, name, None)
        if value is not None and value != 1:
            raise HTTPException(
                status_code=400, detail=f"{name} must be 1: a request gets one answer. Ask again for another one."
            )


def _note_foreign_samplers(request: Any, observability: dict[str, Any]) -> None:
    """Name the samplers a client asks for that nothing here has. Some clients send them all, so nobody is refused."""
    asked = [
        name for name, off in _FOREIGN_SAMPLERS.items()
        if (value := getattr(request, name, None)) is not None and value != off
    ]
    if asked:
        observability["client_sampler_fields_ignored"] = [
            *(observability.get("client_sampler_fields_ignored") or ()), *asked
        ]


def _resolve_client_controls(
    request: Any,
    *,
    client_controls_allowed: bool,
    observability: dict[str, Any],
    server_default_min_p: float = 0.0,
) -> dict[str, Any]:
    """``logit_bias``, ``min_p`` and ``repetition_penalty`` as SamplerConfig fields.

    The request models accept them as extra fields; until 2.13 they were parsed and then
    dropped before sampling. They follow the same ownership policy as the other sampler
    fields. A malformed value is a 400 naming the field; a well-formed one is carried to
    the sampler, and a backend whose fast path cannot apply it routes the request to a
    path that does (counted there).
    """
    from fastapi import HTTPException

    _note_foreign_samplers(request, observability)
    sent = {
        name: getattr(request, name, None)
        for name in ("logit_bias", "min_p", "repetition_penalty")
        if getattr(request, name, None) is not None
    }
    if "repetition_penalty" not in sent and getattr(request, "repeat_penalty", None) is not None:
        sent["repetition_penalty"] = request.repeat_penalty  # its name in many local servers
    if not sent:
        return {}
    if not client_controls_allowed:
        ignored = list(observability.get("client_sampler_fields_ignored") or [])
        observability["client_sampler_fields_ignored"] = ignored + sorted(sent)
        return {}
    try:
        controls = parse_client_controls(**sent)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    observability["request_client_controls"] = {
        name: (len(value) if name == "logit_bias" else value) for name, value in controls.items()
    }
    # Only active controls require a solo sampler. Keep explicit defaults in telemetry,
    # except preserve an explicit min_p=0.0 override when the server carries a non-zero
    # family default (e.g. Mistral 5 Nano's min_p=0.005).
    active = {name: controls[name] for name in client_controls(SamplerConfig(**controls))}
    if (
        "min_p" in controls
        and "min_p" not in active
        and float(server_default_min_p or 0.0) > 0.0
    ):
        active["min_p"] = float(controls["min_p"])
    return active


def _resolve_sampler(
    state: Any,
    request: Any,
    *,
    client_controls_allowed: bool,
    messages_for_generation: list[Any],
    tools_active: bool,
    observability: dict[str, Any],
) -> tuple[float, float, int, float | None, float | None, SamplerConfig | None]:
    """Sampler ownership, OpenCode overrides, and server-default fallback.

    Shared by chat and completions so both surface identical effective_*
    telemetry and identical draft-sampler resolution inputs.
    """
    srv = _srv()
    observability["managed_client_controls"] = srv._managed_client_controls(state)
    if client_controls_allowed:
        srv._reject_non_finite_sampler_controls(request)
    sampler_temperature = request.temperature if client_controls_allowed else None
    sampler_top_p = request.top_p if client_controls_allowed else None
    sampler_top_k = request.top_k if client_controls_allowed else None
    if sampler_top_p is not None and sampler_top_p <= 0.0:
        # The less top-p keeps, the closer it comes to the likeliest word alone. The samplers read 0 as "off".
        sampler_top_p, sampler_top_k = 1.0, 1
    # Penalties follow the same control-ownership policy as the other
    # sampler fields; None falls through to the server default inside
    # _generation_params (request value > server default > 0.0).
    sampler_presence_penalty = (
        request.presence_penalty if client_controls_allowed else None
    )
    sampler_frequency_penalty = (
        request.frequency_penalty if client_controls_allowed else None
    )
    observability["request_temperature"] = request.temperature
    observability["request_top_p"] = request.top_p
    observability["request_top_k"] = request.top_k
    if request.presence_penalty is not None:
        observability["request_presence_penalty"] = request.presence_penalty
    if request.frequency_penalty is not None:
        observability["request_frequency_penalty"] = request.frequency_penalty
    ignored_sampler_fields = [
        name
        for name, value in (
            ("temperature", request.temperature),
            ("top_p", request.top_p),
            ("top_k", request.top_k),
            ("presence_penalty", request.presence_penalty),
            ("frequency_penalty", request.frequency_penalty),
        )
        if value is not None and not client_controls_allowed
    ]
    if ignored_sampler_fields:
        observability["client_sampler_fields_ignored"] = ignored_sampler_fields
    target_sampler_override = None
    if srv._managed_client_controls(state) != "client":
        target_sampler_override = srv._opencode_default_sampler_override(
            messages=messages_for_generation,
            tools_active=tools_active,
            request_temperature=request.temperature,
            request_top_p=request.top_p,
            request_top_k=request.top_k,
            request_observability=observability,
            default_temperature=getattr(state.args, "temperature", DEFAULT_TEMPERATURE),
            default_top_p=getattr(state.args, "top_p", DEFAULT_TOP_P),
            default_top_k=getattr(state.args, "top_k", DEFAULT_TOP_K),
        )
    # The OpenCode normalization overrides the TARGET sampler only. The
    # draft sampler is deliberately NOT injected as a request value:
    # server-injected values are launch_default ownership, not
    # request_explicit, so the per-request draft resolution (family curve +
    # greedy coupling) still runs against the launch policy (F9).
    request_draft_sampler: SamplerConfig | None = None
    if target_sampler_override is not None:
        sampler_temperature = target_sampler_override.temperature
        sampler_top_p = target_sampler_override.top_p
        sampler_top_k = target_sampler_override.top_k
        srv._opencode_launch_default_draft_policy(state, observability)
    if sampler_temperature is None:
        default_temperature = getattr(state.args, "temperature", None)
        sampler_temperature = (
            DEFAULT_TEMPERATURE if default_temperature is None else default_temperature
        )
    if sampler_top_p is None:
        default_top_p = getattr(state.args, "top_p", None)
        sampler_top_p = DEFAULT_TOP_P if default_top_p is None else default_top_p
    if sampler_top_k is None:
        default_top_k = getattr(state.args, "top_k", None)
        sampler_top_k = DEFAULT_TOP_K if default_top_k is None else default_top_k
    observability["effective_temperature"] = float(sampler_temperature)
    observability["effective_top_p"] = float(sampler_top_p)
    observability["effective_top_k"] = int(sampler_top_k)
    observability["effective_presence_penalty"] = float(
        sampler_presence_penalty
        if sampler_presence_penalty is not None
        else getattr(state.args, "default_presence_penalty", 0.0) or 0.0
    )
    observability["effective_frequency_penalty"] = float(
        sampler_frequency_penalty
        if sampler_frequency_penalty is not None
        else getattr(state.args, "default_frequency_penalty", 0.0) or 0.0
    )
    return (
        sampler_temperature,
        sampler_top_p,
        sampler_top_k,
        sampler_presence_penalty,
        sampler_frequency_penalty,
        request_draft_sampler,
    )


def _control_ownership_observability(
    request: Any,
    *,
    client_controls_allowed: bool,
    observability: dict[str, Any],
    thinking_controls_allowed: bool | None = None,
) -> None:
    srv = _srv()
    thinking_allowed = (
        client_controls_allowed
        if thinking_controls_allowed is None
        else thinking_controls_allowed
    )
    observability["mtplx_control_owner"] = (
        "client" if client_controls_allowed else "server"
    )
    observability["client_controls_allowed"] = bool(client_controls_allowed)
    observability["thinking_controls_allowed"] = bool(thinking_allowed)
    if not client_controls_allowed:
        ignored_fields = srv._ignored_client_control_fields(request)
        if thinking_allowed:
            ignored_fields = [
                field
                for field in ignored_fields
                if field not in ("enable_thinking", "reasoning_effort")
            ]
        if ignored_fields:
            observability["client_control_fields_ignored"] = ignored_fields


def _resolve_completions_policy(
    state: Any,
    request: Any,
    *,
    headers: dict[str, str],
    metadata: dict[str, Any],
    prompt_tokens: int,
) -> RequestPolicy:
    srv = _srv()
    observability: dict[str, Any] = {}
    client_controls_allowed = srv._client_controls_allowed(headers, metadata, state=state)
    request_generation_mode = srv._request_generation_mode_for_generation(
        state,
        request,
        allow_client_controls=client_controls_allowed,
    )
    request_depth = srv._request_depth_for_generation(
        state,
        request,
        generation_mode=request_generation_mode,
        allow_client_controls=client_controls_allowed,
    )
    effective_request_depth, long_context_depth_policy = (
        srv._long_context_mtp_depth_policy_for_request(
            state,
            generation_mode=request_generation_mode,
            request_depth=request_depth,
            prompt_tokens=prompt_tokens,
        )
    )
    # Seed the client hint before sampler resolution: the OpenCode override
    # keys off it. A raw-prompt request has no transcript, so the override
    # can never fire here; routing through the shared resolver keeps the
    # telemetry and fallback identical to chat by construction.
    observability["request_client_hint"] = srv._request_client_hint_from_headers(
        headers, metadata
    )
    # Behavior branches key on per-request evidence only; the env-inclusive
    # hint above is an observability label (F1 — the launch env must never
    # steer another client's request).
    observability["request_client_evidence"] = srv._request_client_hint_from_request(
        headers, metadata
    )
    observability["request_generation_mode"] = request_generation_mode
    observability["request_depth"] = int(request_depth)
    observability["request_effective_mtp_depth"] = int(effective_request_depth)
    _control_ownership_observability(
        request,
        client_controls_allowed=client_controls_allowed,
        observability=observability,
    )
    _refuse_more_answers(request)
    (
        sampler_temperature,
        sampler_top_p,
        sampler_top_k,
        sampler_presence_penalty,
        sampler_frequency_penalty,
        request_draft_sampler,
    ) = _resolve_sampler(
        state,
        request,
        client_controls_allowed=client_controls_allowed,
        messages_for_generation=[],
        tools_active=False,
        observability=observability,
    )
    sampler_client_controls = _resolve_client_controls(
        request,
        client_controls_allowed=client_controls_allowed,
        observability=observability,
        server_default_min_p=float(
            getattr(getattr(state, "args", None), "min_p", 0.0) or 0.0
        ),
    )
    return RequestPolicy(
        endpoint="completions",
        client_controls_allowed=client_controls_allowed,
        request_generation_mode=request_generation_mode,
        request_depth=request_depth,
        effective_request_depth=effective_request_depth,
        long_context_depth_policy=long_context_depth_policy,
        sampler_temperature=sampler_temperature,
        sampler_top_p=sampler_top_p,
        sampler_top_k=sampler_top_k,
        sampler_presence_penalty=sampler_presence_penalty,
        sampler_frequency_penalty=sampler_frequency_penalty,
        sampler_client_controls=sampler_client_controls,
        request_draft_sampler=request_draft_sampler,
        observability=observability,
    )


def resolve_request_policy(
    state: Any,
    request: Any,
    *,
    headers: dict[str, str],
    metadata: dict[str, Any],
    endpoint: str = "chat",
    prompt_tokens: int | None = None,
) -> RequestPolicy:
    """Resolve the per-request policy for one serving endpoint.

    ``endpoint`` selects the profile:

    - ``"chat"`` — full pipeline. Raises :class:`BackgroundBusyBypass` for
      a busy background request, and HTTP 400 for invalid generation mode,
      depth, or non-finite sampler params (in that order). Depth policies
      that need the prompt length are applied later via
      :meth:`RequestPolicy.with_prompt_tokens`.
    - ``"count_tokens"`` — the encode-relevant front half only: unfiltered
      requested tools, plain canonicalization, backend chat policy,
      thinking/effort, tool prompt mode. Never raises for mode/depth/
      sampler fields because it never resolves them.
    - ``"completions"`` — no transcript or tool policy; resolves controls,
      mode, depth (``prompt_tokens`` is required and known up front), and
      the shared sampler block.
    """
    if endpoint == "completions":
        if prompt_tokens is None:
            raise ValueError("completions policy requires prompt_tokens")
        return _resolve_completions_policy(
            state,
            request,
            headers=headers,
            metadata=metadata,
            prompt_tokens=prompt_tokens,
        )
    if endpoint not in {"chat", "count_tokens"}:
        raise ValueError(f"unknown request-policy endpoint: {endpoint!r}")
    srv = _srv()
    chat = endpoint == "chat"
    observability: dict[str, Any] = {}

    opencode_client = srv._is_opencode_client(headers=headers, metadata=metadata)
    requested_tool_specs = srv._normalize_tool_specs(request.tools)
    if chat:
        tool_specs = srv._filter_tool_specs_for_request(
            requested_tool_specs,
            request.messages,
            tool_choice=request.tool_choice,
            client_manages_tools=opencode_client,
        )
        tools_active = srv._tools_active_for_request(tool_specs, request.tool_choice)
    else:
        # count_tokens counts the prompt a client would be billed for from
        # its own declared toolset: no bridge filtering, no contracts.
        tool_specs = requested_tool_specs
        tools_active = srv._tools_active_for_request(
            requested_tool_specs,
            request.tool_choice,
        )
    raw_tool_result_history_present = any(
        str(message.role).lower() == "tool" for message in request.messages
    )
    agent_transcript_tools_active = bool(
        tools_active
        or (
            chat
            and requested_tool_specs
            and raw_tool_result_history_present
            and srv._is_read_only_inspection_request(
                srv._last_user_text(request.messages)
            )
        )
    )
    read_only_force_answer_contract_active = bool(
        chat
        and srv._request_should_force_answer_for_read_only_inspection(request.messages)
    )
    if read_only_force_answer_contract_active:
        if srv._tool_result_message_count(
            request.messages
        ) > 0 and srv._request_explicit_single_tool_then_answer(request.messages):
            # Explicit "use one tool then answer": the forced final turn
            # generates tool-free, and turn-level tool state/observability
            # must agree (zero remaining tools, read_only_force_answer:v1
            # policy version).
            tool_specs = []
            tools_active = False
        else:
            # Read-budget force answer: keep the REQUESTED toolset
            # byte-identical to every prior round of this loop. Filtering
            # to a read-only subset rewrote the rendered tool contract in
            # the system prompt, so the largest prompt of the session (the
            # forced final answer) diverged from every banked prefix at
            # token ~3 and re-prefilled fully cold (measured 2026-07-04:
            # 13.2k tokens, TTFT 21s). The appended force-answer user
            # message carries the "answer now, no more tools" conditioning;
            # prefix stability owns the toolset bytes.
            pass
    # A per-turn tool prohibition controls execution, not the declared
    # schema prefix. Keep the same prompt tools on auto -> none -> auto;
    # the existing trailing no-tool contract closes the tool phase, and
    # tools_active still governs parsing/emission of calls.
    # Tools loaded on demand (Anthropic tool search) are declared for the
    # parser but never rendered in the tool section: the conversation carries
    # each one's definition where the client loaded it, so a load leaves the
    # prompt's prefix as it was.
    deferred_tool_names = getattr(request, "deferred_tool_names", frozenset())
    prompt_tool_specs = (
        _without_deferred_tools(tool_specs, deferred_tool_names)
        if tools_active or srv._tool_choice_disables_tools(request.tool_choice)
        else None
    )
    # Codex sends a compaction with the whole conversation and no tools. The template writes the tools first, so the
    # prompt left the chat in memory at its 11th token, and the chat was read from the start again when it was longest.
    # The compaction shows the tools of the thread's last turn, as that turn did, and cannot call one.
    never_a_tool_call: dict[str, Any] = {}
    codex_thread, codex_kind = _codex_turn(headers) if chat else ("", "")
    if codex_thread:
        shown = vars(state).setdefault("codex_tools", {})
        if tools_active:
            shown.pop(codex_thread, None)
            shown[codex_thread] = prompt_tool_specs
            while len(shown) > CODEX_THREADS_KEPT:
                del shown[next(iter(shown))]
        elif codex_kind == "compaction" and not requested_tool_specs and shown.get(codex_thread):
            never_a_tool_call = _never_a_tool_call(state)
            if never_a_tool_call:
                prompt_tool_specs, agent_transcript_tools_active = shown[codex_thread], True
    no_tools_contract_applies = bool(
        chat
        and not read_only_force_answer_contract_active
        and srv._should_add_no_tool_contract(
            requested_tools=requested_tool_specs,
            tools_active=tools_active,
            messages=request.messages,
        )
    )
    # A tool loop's FINAL round (tool results already in this turn,
    # tools now disabled) must synthesize a full answer — it gets
    # the post-tool contract instead of the terse direct-reply one,
    # whose no-lists/no-analysis clauses clip searched answers.
    post_tool_answer_contract_active = bool(
        no_tools_contract_applies
        and srv._turn_tail_contains_tool_results(request.messages)
    )
    no_tools_contract_active = bool(
        no_tools_contract_applies and not post_tool_answer_contract_active
    )
    client_controls_allowed = srv._client_controls_allowed(headers, metadata, state=state)
    thinking_controls_allowed = srv._client_thinking_controls_allowed(
        headers, metadata, state=state
    )
    pi_convergence_contract_active = bool(
        chat
        and not read_only_force_answer_contract_active
        and not no_tools_contract_active
        and not post_tool_answer_contract_active
        and srv._request_should_add_pi_convergence_contract(
            request.messages,
            headers=headers,
            metadata=metadata,
            tools_active=agent_transcript_tools_active,
        )
    )
    opencode_prompt_contract_profile = (
        srv._opencode_prompt_contract_profile(
            request.messages,
            headers=headers,
            metadata=metadata,
            tool_choice=request.tool_choice,
        )
        if chat
        else None
    )
    opencode_prompt_contract_system_prompt = (
        srv._opencode_prompt_contract_system_prompt(opencode_prompt_contract_profile)
        if chat
        else None
    )
    opencode_simple_chat_contract_active = False
    # A turn that forbids calls still shows its tools (above). Its history must read as on the turns around it too:
    # this pass joins adjacent user messages, and without it the prompt left the cached one at the first such pair.
    canonicalize_with_tools = agent_transcript_tools_active or bool(prompt_tool_specs)
    if chat:
        messages_for_generation, transcript_stats = srv._canonicalize_agent_transcript(
            request.messages,
            tools_active=canonicalize_with_tools,
            replace_simple_chitchat_system_prompt=False,
            initial_client_system_prompt=opencode_prompt_contract_system_prompt,
        )
    else:
        messages_for_generation, transcript_stats = srv._canonicalize_agent_transcript(
            request.messages,
            tools_active=canonicalize_with_tools,
        )
    messages_for_generation, backend_chat_policy_active = (
        srv._with_backend_chat_policy(
            state,
            messages_for_generation,
        )
    )
    # The client never echoes our request-only closing instructions. Keep
    # the unsteered history for postcommit, rather than banking a suffix
    # that moves the next turn's divergence ahead of the entire answer.
    messages_before_turn_contract = list(messages_for_generation)
    if chat:
        if read_only_force_answer_contract_active:
            messages_for_generation = (
                srv._with_mtplx_read_only_force_answer_contract(
                    messages_for_generation
                )
            )
        elif post_tool_answer_contract_active:
            messages_for_generation = srv._with_mtplx_post_tool_answer_contract(
                messages_for_generation
            )
        elif no_tools_contract_active:
            messages_for_generation = srv._with_mtplx_no_tool_contract(
                messages_for_generation
            )
        elif pi_convergence_contract_active:
            messages_for_generation = srv._with_mtplx_pi_convergence_contract(
                messages_for_generation
            )
    # Only the repairs of a turn with tools ask for it.
    read_only_inspection_request = bool(
        chat
        and tools_active
        and srv._is_read_only_inspection_request(
            srv._last_user_text(messages_for_generation)
        )
    )
    tool_result_history_present = any(
        str(message.role).lower() == "tool" for message in messages_for_generation
    )
    raw_messages_for_postcommit = (
        list(request.messages)
        if read_only_force_answer_contract_active
        else (
            messages_before_turn_contract
            if (
                no_tools_contract_active
                or post_tool_answer_contract_active
                or pi_convergence_contract_active
                or opencode_prompt_contract_profile is not None
                or backend_chat_policy_active
            )
            else list(request.messages)
        )
    )
    postcommit_tool_specs = (
        prompt_tool_specs
        if prompt_tool_specs
        else (
            _without_deferred_tools(requested_tool_specs, deferred_tool_names)
            if agent_transcript_tools_active
            else None
        )
    )

    def is_background(main_system_hash: str | None) -> bool:
        return srv.is_background_request(
            messages=messages_for_generation,
            max_tokens=srv._request_max_tokens(request),
            headers=headers,
            metadata=metadata,
            main_system_hash=main_system_hash,
        )

    background = bool(chat and is_background(state.main_system_prompt_hash))
    if background and (
        state.has_foreground()
        or state.lock.locked()
        or srv._foreground_model_work_pending(state)
    ):
        if is_background(None):
            raise BackgroundBusyBypass()
        # Only its system prompt made it look like one. Another program's short question is served beside the others.
        background = False
    thinking_enabled = srv._thinking_enabled_for_request(
        state,
        request,
        allow_client_controls=thinking_controls_allowed,
    )
    reasoning_effort = srv._reasoning_effort_for_state(
        state,
        thinking_enabled=thinking_enabled,
        request_effort=request.reasoning_effort,
        allow_client_controls=thinking_controls_allowed,
    )
    # A classifier request needs only a verdict, so it runs with thinking off.
    if chat and request.auto_mode_classifier:
        thinking_enabled, reasoning_effort = False, None
    if (
        read_only_force_answer_contract_active
        and srv._reasoning_parser_for_state(state) == "gemma4"
    ):
        thinking_enabled = False
    aime_visible_working = bool(
        chat
        and srv._aime_visible_working_for_request(metadata)
        and thinking_enabled
        and srv._reasoning_parser_for_state(state) in {"qwen3", "step3p5"}
    )
    has_vision_input = bool(
        srv._messages_contain_vision_images(request.messages)
        or srv._messages_contain_vision_images(messages_for_generation)
    )
    tool_prompt_mode, tool_prompt_mode_resolution = srv._tool_prompt_mode_for_request(
        state.args,
        headers=headers,
        metadata=metadata,
        tools_active=bool(prompt_tool_specs),
        backend=srv._backend_descriptor(state),
        prefers_parallel_tool_calls=srv._request_prefers_parallel_tool_calls(
            request
        ),
        has_vision_input=has_vision_input,
    )
    template_tool_prompt_mode = tool_prompt_mode
    if chat and read_only_force_answer_contract_active and tools_active:
        # Read-budget force-answer turns keep the SAME template mode as
        # every prior round. The earlier hybrid switch re-rendered the
        # system prompt with full "# Tools" schemas, so the forced final
        # turn's prompt diverged from all banked prefixes at token ~3 and
        # re-prefilled fully cold — the fingerprint compatibility shim
        # could not help because the BYTES differed (2026-07-04 fix).
        # The appended contract user message is a pure suffix and owns
        # the force-answer conditioning.
        tool_prompt_mode_resolution = {
            **tool_prompt_mode_resolution,
            "tool_prompt_mode_source": "read_only_force_answer_prefix_stable",
        }
    postcommit_tool_prompt_mode = tool_prompt_mode
    if chat and postcommit_tool_specs and not tools_active:
        postcommit_tool_prompt_mode, _ = srv._tool_prompt_mode_for_request(
            state.args,
            headers=headers,
            metadata=metadata,
            tools_active=True,
            backend=srv._backend_descriptor(state),
            prefers_parallel_tool_calls=srv._request_prefers_parallel_tool_calls(
                request
            ),
            has_vision_input=has_vision_input,
        )
    if not chat:
        return RequestPolicy(
            endpoint=endpoint,
            opencode_client=opencode_client,
            requested_tool_specs=requested_tool_specs,
            tool_specs=tool_specs,
            tools_active=tools_active,
            prompt_tool_specs=prompt_tool_specs,
            agent_transcript_tools_active=agent_transcript_tools_active,
            postcommit_tool_specs=postcommit_tool_specs,
            backend_chat_policy_active=backend_chat_policy_active,
            messages_for_generation=messages_for_generation,
            transcript_stats=transcript_stats,
            raw_messages_for_postcommit=raw_messages_for_postcommit,
            tool_result_history_present=tool_result_history_present,
            thinking_enabled=thinking_enabled,
            reasoning_effort=reasoning_effort,
            client_controls_allowed=client_controls_allowed,
            tool_prompt_mode=tool_prompt_mode,
            template_tool_prompt_mode=template_tool_prompt_mode,
            tool_prompt_mode_resolution=tool_prompt_mode_resolution,
            postcommit_tool_prompt_mode=postcommit_tool_prompt_mode,
        )
    request_generation_mode = srv._request_generation_mode_for_generation(
        state,
        request,
        allow_client_controls=client_controls_allowed,
    )
    request_depth = srv._request_depth_for_generation(
        state,
        request,
        generation_mode=request_generation_mode,
        allow_client_controls=client_controls_allowed,
    )
    transient_suffix_contract_active = bool(
        read_only_force_answer_contract_active
        or pi_convergence_contract_active
        # Suffix contracts since audit F11 #6: they no longer rewrite msg0,
        # so entries banked WITHOUT the contract stay byte-compatible
        # prefixes and restore/postcommit must use the contract-free
        # fingerprint on the flip turn (same mechanism as Pi convergence).
        or no_tools_contract_active
        or post_tool_answer_contract_active
    )

    observability["request_client_hint"] = srv._request_client_hint_from_headers(
        headers, metadata
    )
    observability["request_client_evidence"] = srv._request_client_hint_from_request(
        headers, metadata
    )
    server_reasoning_mode = getattr(state.args, "reasoning", None)
    if server_reasoning_mode not in {"auto", "on", "off"}:
        server_reasoning_mode = (
            "on" if bool(getattr(state.args, "enable_thinking", True)) else "off"
        )
    explicit_thinking = srv._request_explicit_enable_thinking(
        request, allow_client_controls=thinking_controls_allowed
    )
    if explicit_thinking is not None:
        request_reasoning_mode = "on" if explicit_thinking else "off"
    elif not thinking_controls_allowed and not thinking_enabled:
        request_reasoning_mode = "off"
    else:
        request_reasoning_mode = server_reasoning_mode
    observability["request_reasoning_mode"] = request_reasoning_mode
    observability["request_enable_thinking"] = bool(thinking_enabled)
    observability["request_reasoning_effort"] = reasoning_effort
    if thinking_enabled and thinking_controls_allowed:
        # A cap on its own thinking is one of the client's thinking controls.
        observability.update(srv._client_thinking_budget(request))
    observability.update(
        _responses_reasoning_observability(metadata, reasoning_effort)
    )
    observability["request_enable_thinking_override"] = explicit_thinking is not None
    _control_ownership_observability(
        request,
        client_controls_allowed=client_controls_allowed,
        thinking_controls_allowed=thinking_controls_allowed,
        observability=observability,
    )
    observability["request_reasoning_parser"] = srv._reasoning_parser_for_state(state)
    observability["request_read_only_inspection_force_answer"] = bool(
        read_only_force_answer_contract_active
    )
    observability["request_read_only_inspection_tool_result_count"] = (
        srv._tool_result_message_count(request.messages)
    )
    observability["request_read_only_inspection_force_answer_after_tools"] = (
        srv._read_only_inspection_force_answer_after_tools()
    )
    observability["request_pi_convergence_contract"] = bool(
        pi_convergence_contract_active
    )
    observability["request_pi_convergence_tool_result_count"] = (
        srv._tool_result_message_count(request.messages)
    )
    observability["request_pi_convergence_after_tools"] = (
        srv._pi_convergence_after_tools()
    )
    observability["opencode_simple_chat_contract_active"] = bool(
        opencode_simple_chat_contract_active
    )
    observability["opencode_prompt_contract_profile"] = (
        opencode_prompt_contract_profile or "none"
    )
    observability["backend_chat_policy_active"] = bool(backend_chat_policy_active)
    observability["request_effective_message_count"] = len(messages_for_generation)
    observability["request_effective_message_roles"] = [
        message.role for message in messages_for_generation
    ]
    observability["request_effective_message_chars"] = [
        len(srv._content_to_text(message.content))
        for message in messages_for_generation
    ]
    observability["preserve_thinking"] = getattr(
        state.args, "preserve_thinking", "auto"
    )
    observability["preserve_thinking_effective"] = srv._preserve_thinking_effective(
        state.args
    )
    observability["reasoning_history_mode"] = srv._reasoning_history_mode(state)
    observability["strip_assistant_reasoning_history"] = bool(
        state.args.strip_assistant_reasoning_history
    )
    observability.update(
        srv._bridge_policy_observability(
            tools_active=tools_active,
            tool_prompt_mode=template_tool_prompt_mode,
            no_tools_contract_active=no_tools_contract_active,
            read_only_force_answer_contract_active=read_only_force_answer_contract_active,
            pi_convergence_contract_active=pi_convergence_contract_active,
            post_tool_answer_contract_active=post_tool_answer_contract_active,
        )
    )
    observability.update(tool_prompt_mode_resolution)
    requested_tool_names = [
        name for tool in (request.tools or []) if (name := srv._tool_spec_name(tool))
    ]
    filtered_tool_names = srv._tool_names(tool_specs) if tools_active else []
    hidden_tool_names = [
        name for name in requested_tool_names if name not in filtered_tool_names
    ]
    observability.update(
        {
            "request_filtered_tool_count": len(filtered_tool_names),
            "request_filtered_tool_names": filtered_tool_names,
            "request_hidden_tool_names": hidden_tool_names,
            "request_tools_hidden_by_bridge": bool(hidden_tool_names),
            "request_deferred_tool_count": len(deferred_tool_names),
            "request_loaded_tool_count": len(
                getattr(request, "loaded_tool_names", ())
            ),
            # Asked to load on demand, declared up front instead: the served
            # template does not list tools the way a loaded one is written.
            "request_defer_loading_declined_count": len(
                getattr(request, "defer_loading_declined_names", ())
            ),
        }
    )
    chat_template_report = getattr(state, "chat_template_report", {}) or {}
    observability.update(
        {
            "chat_template_profile": str(
                chat_template_report.get("profile")
                or getattr(
                    state, "chat_template_profile", srv._CHAT_TEMPLATE_PROFILE_LOCAL
                )
            ),
            "chat_template_source": chat_template_report.get("source"),
            "chat_template_path": chat_template_report.get("path"),
            "chat_template_hash": state.template_hash,
        }
    )
    observability.update(transcript_stats.to_metrics())
    _refuse_more_answers(request)
    (
        sampler_temperature,
        sampler_top_p,
        sampler_top_k,
        sampler_presence_penalty,
        sampler_frequency_penalty,
        request_draft_sampler,
    ) = _resolve_sampler(
        state,
        request,
        client_controls_allowed=client_controls_allowed,
        messages_for_generation=messages_for_generation,
        tools_active=tools_active,
        observability=observability,
    )
    sampler_client_controls = _resolve_client_controls(
        request,
        client_controls_allowed=client_controls_allowed,
        observability=observability,
        server_default_min_p=float(
            getattr(getattr(state, "args", None), "min_p", 0.0) or 0.0
        ),
    )
    sampler_client_controls.update(never_a_tool_call)
    return RequestPolicy(
        endpoint=endpoint,
        opencode_client=opencode_client,
        requested_tool_specs=requested_tool_specs,
        tool_specs=tool_specs,
        tools_active=tools_active,
        prompt_tool_specs=prompt_tool_specs,
        agent_transcript_tools_active=agent_transcript_tools_active,
        postcommit_tool_specs=postcommit_tool_specs,
        read_only_force_answer_contract_active=read_only_force_answer_contract_active,
        no_tools_contract_active=no_tools_contract_active,
        post_tool_answer_contract_active=post_tool_answer_contract_active,
        pi_convergence_contract_active=pi_convergence_contract_active,
        opencode_simple_chat_contract_active=opencode_simple_chat_contract_active,
        opencode_prompt_contract_profile=opencode_prompt_contract_profile,
        transient_suffix_contract_active=transient_suffix_contract_active,
        backend_chat_policy_active=backend_chat_policy_active,
        messages_for_generation=messages_for_generation,
        transcript_stats=transcript_stats,
        raw_messages_for_postcommit=raw_messages_for_postcommit,
        read_only_inspection_request=read_only_inspection_request,
        tool_result_history_present=tool_result_history_present,
        background=background,
        thinking_enabled=thinking_enabled,
        reasoning_effort=reasoning_effort,
        aime_visible_working=aime_visible_working,
        client_controls_allowed=client_controls_allowed,
        tool_prompt_mode=tool_prompt_mode,
        template_tool_prompt_mode=template_tool_prompt_mode,
        tool_prompt_mode_resolution=tool_prompt_mode_resolution,
        postcommit_tool_prompt_mode=postcommit_tool_prompt_mode,
        request_generation_mode=request_generation_mode,
        request_depth=request_depth,
        effective_request_depth=request_depth,
        sampler_temperature=sampler_temperature,
        sampler_top_p=sampler_top_p,
        sampler_top_k=sampler_top_k,
        sampler_presence_penalty=sampler_presence_penalty,
        sampler_frequency_penalty=sampler_frequency_penalty,
        sampler_client_controls=sampler_client_controls,
        request_draft_sampler=request_draft_sampler,
        observability=observability,
    )
