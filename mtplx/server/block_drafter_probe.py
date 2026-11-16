"""Diagnostic routes for the drafter lane, measured on the model this server holds.

Registered only when ``MTPLX_BLOCK_DRAFTER_PROBE_DIR`` names a folder of
drafter checkpoints (a request names drafters by their folder inside it):

- ``block-drafter``: a block drafter's tokens per round on a prompt, with
  exact acceptance at full block width (``context_positions`` starts each
  drafter from only that many of the prompt's last positions).
- ``verify-widths``: what one verify forward costs at each width, at a
  prompt's context.

Both take the model lock like a generation and read their prompt with the
chat route's own encoder (``enable_thinking`` and ``reasoning_effort`` as
request fields; thinking is off unless sent). Both log each phase as it ends
and return the phase timings; with ``deadline_s`` they stop measuring once it
has passed and return what they have. Drafters stay loaded for the server's
life.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

PROBE_DIR_ENV = "MTPLX_BLOCK_DRAFTER_PROBE_DIR"
PREFIX = "/v1/mtplx/diagnostics"


def _deadline(body: dict[str, Any]) -> float | None:
    """``deadline_s``: past it, a probe stops measuring and returns what it has."""

    return float(body["deadline_s"]) if body.get("deadline_s") else None


def register_block_drafter_probe(app: FastAPI, state: Any) -> None:
    configured = os.environ.get(PROBE_DIR_ENV, "").strip()
    if not configured:
        return
    root = Path(configured).expanduser().resolve()
    loaded: dict[str, Any] = {}

    def drafter(name: str):
        path = (root / name).resolve()
        if path.parent != root or not (path / "config.json").is_file():
            raise HTTPException(status_code=404, detail=f"no drafter {name!r} in {root}")
        if name not in loaded:
            from ..block_draft.model import load_block_drafter

            loaded[name] = load_block_drafter(path)
        return loaded[name]

    def prompt(body: dict[str, Any]) -> list[int]:
        # The chat route's own thinking and effort rules and its own encoder,
        # so a probe reads the very ids a one-turn product request with the
        # same messages, thinking and effort reads.
        from . import openai as chat

        request = chat.ChatCompletionRequest(
            messages=body["messages"],
            enable_thinking=bool(body.get("enable_thinking", False)),
            reasoning_effort=body.get("reasoning_effort"),
        )
        allowed = chat._client_thinking_controls_allowed({}, {}, state=state)
        thinking = chat._thinking_enabled_for_request(state, request, allow_client_controls=allowed)
        effort = chat._reasoning_effort_for_state(
            state, thinking_enabled=thinking, request_effort=request.reasoning_effort, allow_client_controls=allowed
        )
        return chat._encode_messages(state.runtime.tokenizer, request.messages, enable_thinking=thinking, reasoning_effort=effort)

    def text_model() -> Any:
        return getattr(state.runtime.model, "language_model", state.runtime.model)

    def block_drafter(body: dict[str, Any]) -> dict[str, Any]:
        from ..block_draft.chain import Sampler
        from ..block_draft.probe import measure, product_cache_layout

        drafters = [drafter(str(name)) for name in body["drafters"]]
        tokenizer = state.runtime.tokenizer
        stop_ids = frozenset(int(t) for t in (getattr(tokenizer, "eos_token_ids", None) or [tokenizer.eos_token_id]))
        ids = prompt(body)
        make_cache, finish_prefill = product_cache_layout(state.runtime, len(ids))
        return measure(
            text_model(),
            make_cache,
            drafters,
            ids,
            sampler=Sampler(
                temperature=float(body.get("temperature", 1.0)),
                top_p=float(body.get("top_p", 0.95)),
                top_k=int(body.get("top_k", 20)),
            ),
            max_new_tokens=int(body.get("max_new_tokens", 512)),
            seed=int(body.get("seed", 17)),
            stop_ids=stop_ids,
            context_positions=int(body["context_positions"]) if body.get("context_positions") else None,
            deadline_s=_deadline(body),
            finish_prefill=finish_prefill,
        )

    def verify_widths(body: dict[str, Any]) -> dict[str, Any]:
        from ..block_draft.probe import time_verify_widths

        return time_verify_widths(
            state.runtime,
            prompt(body),
            widths=[int(w) for w in body.get("widths", (1, 4, 5, 6, 8, 12, 16))],
            rounds=int(body.get("rounds", 12)),
            routes=tuple(body.get("routes", ("eager", "compiled"))),
            deadline_s=_deadline(body),
        )

    async def under_lock(work: Callable[[dict[str, Any]], dict[str, Any]], body: dict[str, Any]) -> dict[str, Any]:
        def run() -> dict[str, Any]:
            state.begin_foreground()
            state.lock.acquire()
            try:
                return work(body)
            finally:
                state.lock.release()
                state.end_foreground()

        if not body.get("messages"):
            raise HTTPException(status_code=400, detail="messages are required")
        return await asyncio.to_thread(run)

    @app.post(f"{PREFIX}/block-drafter")
    async def block_drafter_route(body: dict[str, Any]) -> dict[str, Any]:
        if not body.get("drafters"):
            raise HTTPException(status_code=400, detail="drafters are required")
        return await under_lock(block_drafter, body)

    @app.post(f"{PREFIX}/verify-widths")
    async def verify_widths_route(body: dict[str, Any]) -> dict[str, Any]:
        return await under_lock(verify_widths, body)
