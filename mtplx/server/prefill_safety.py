"""Shared serving prefill guard construction and prompt-scoring admission."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from typing import Any, Callable, Mapping, Sequence


def prompt_scoring_forward_widths(
    runtime: Any, prompt_tokens: int, requested: int | None
) -> list[int | None]:
    """Scoring's target widths, independent of generation for generic models."""
    from mtplx.generation import PROMPT_SCORING_CHUNK_SIZE

    if getattr(runtime, "backend_id", None) != "gemma4_assistant":
        return [PROMPT_SCORING_CHUNK_SIZE]
    from mtplx.backends.gemma4_assistant import (
        GEMMA4_MIN_PREFILL_CHUNK,
        gemma4_prefill_chunk_tokens,
    )

    default = gemma4_prefill_chunk_tokens(prompt_tokens)
    if default is None:
        return [None]
    first = max(GEMMA4_MIN_PREFILL_CHUNK, int(requested)) if requested else default
    return [first, default] if default < first else [first]


def prompt_scoring_growth(
    state: Any, *, prompt_tokens: int, width: int | None
) -> dict[str, Any]:
    """A fresh target cache and bounded logits; no draft, publish, repage or decode.

    Keep the serving policy's calibrated forward scratch. Charge a float32
    logits buffer beside it, or three such buffers for scoring's cast,
    reduction and selection if that is larger. The two phases share memory.
    """
    from mtplx.generation import PROMPT_SCORING_CHUNK_SIZE, _sustained_prefill_layout
    from mtplx.server import openai as srv

    runtime = state.runtime
    args = srv._runtime_text_args(runtime)
    geometry = srv._admission_geometry(
        state, prefill_width=width, include_block_draft_ring=False
    )
    plan = getattr(state, "memory_plan", None)
    draft_bytes = int(getattr(plan, "mtp_history_bytes_per_token", 0) or 0)
    if srv._runtime_has_qsa_indexer(runtime):
        dim = int(getattr(args, "indexer_head_dim", 128) or 128)
        ratio = max(1, int(getattr(args, "indexer_compress_ratio", 4) or 4))
        shape = srv._attention_shape(runtime)
        if shape is not None:
            draft_bytes += dim * 2 + dim * 2 // ratio + dim * 4 // ratio
            draft_bytes += 2 * shape[1] * shape[2] * 2
    # The memory plan includes the separate MTP head; scoring never builds it.
    draft_bytes = min(geometry.aux_bytes_per_token, draft_bytes)
    geometry = replace(
        geometry,
        live_bytes_per_token=geometry.live_bytes_per_token - draft_bytes,
        paged_bytes_per_token=geometry.paged_bytes_per_token - draft_bytes,
        aux_bytes_per_token=geometry.aux_bytes_per_token - draft_bytes,
    )
    layout = _sustained_prefill_layout()
    if getattr(runtime, "backend_id", None) == "gemma4_assistant":
        from mtplx.backends.gemma4_assistant import gemma4_resident_kv_bytes_per_token

        layout = "contiguous_dense_decode"
        if width is not None and args is not None:
            # No full-prompt sliding KV is retained for the assistant.
            geometry = replace(
                geometry, live_bytes_per_token=gemma4_resident_kv_bytes_per_token(args)
            )
    elif layout == "contiguous_then_repage":
        layout = "contiguous_dense_decode"  # The scorer never calls repage.
    rows = prompt_tokens if width is None else min(prompt_tokens, width)
    forward_scratch, source = srv._admission_scratch_bytes(
        state, rows=rows, prompt_tokens=prompt_tokens, geometry=geometry
    )
    logits_rows = min(rows, PROMPT_SCORING_CHUNK_SIZE)
    logits_bytes = logits_rows * int(getattr(args, "vocab_size", 0) or 0) * 4
    scratch = max(forward_scratch + logits_bytes, 3 * logits_bytes)
    model = srv._admission_growth(
        geometry, prompt_tokens=prompt_tokens, reused_tokens=0,
        restore_copies_prefix=False, layout=layout, source_layout=None,
        output_tokens=0, publish=False, scratch_bytes=scratch,
        context_transient_bytes_per_token=srv._admission_context_transient_per_token(
            geometry, rows=rows, scratch_source=source
        ),
        prefill_chunk_tokens=width,
    )
    # A cache paged from the start can allocate a quantized working copy
    # during its forwards. Retain that charge, but never a decode reservation.
    model["prefill_end_bytes"] += model["quant_working_bytes"]
    model.update(
        workload="prompt_scoring", repage_bytes=0, decode_start_bytes=0,
        growth_bytes=model["prefill_end_bytes"],
        scratch_source=source, scratch_rows=rows, prefill_chunk_tokens=width,
        logits_rows=logits_rows, logits_bytes=logits_bytes,
        chunk_bytes=srv._admission_chunk_bytes(geometry, rows, scratch),
    )
    return model


_WIDE_CHUNK_ADMISSION_REFUSED_REASON = (
    "the prefill admission priced the wider chunk with the rest of the "
    "request after reclaiming what it could and it did not fit under the "
    "memory line; the request's prefill_admission_shed receipt carries the "
    "arithmetic"
)

#: Width steps for a wide Flash-Next read: the buffer pool is handed back after
#: every chunk, and a chunk that no longer fits steps down a rung instead of
#: being refused.  On by default.  At the served 4,096-token width a cold 130K
#: read on Optimized Speed peaked at 93.5 GB against 96.1 to 97.2 GB, at the
#: same speed, with the same answer (M5 Max 128 GB, 16 November 2026: one arm
#: against the day's four baseline reads).  Still owed: the interleaved pair
#: on Optimized Speed and on Bare Speed.  ``MTPLX_QWEN4_PREFILL_WIDTH_STEPS=0``
#: restores the fixed plan.
PREFILL_WIDTH_STEPS_ENV = "MTPLX_QWEN4_PREFILL_WIDTH_STEPS"


def prefill_width_steps_enabled() -> bool:
    raw = (os.environ.get(PREFILL_WIDTH_STEPS_ENV) or "").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def prefill_width_step(
    rungs: Sequence[int],
    current: int,
    engine_bytes: int,
    limit_bytes: int,
    price: Callable[[int], int],
) -> int | None:
    """The widest rung no wider than ``current`` whose next chunk fits.

    ``price`` is the per-chunk reserve the memory guard charges a width. None
    when even the narrowest rung would carry the engine past its limit: the
    guard then refuses, as it does today.
    """

    for width in sorted({int(r) for r in rungs if 0 < int(r) <= int(current)}, reverse=True):
        if int(engine_bytes) + int(price(width)) <= int(limit_bytes):
            return width
    return None


PREFILL_SKIP_CACHE_CLEAR_ENV = "MTPLX_PREFILL_SKIP_CACHE_CLEAR"
# Law 5 floor: Macs under 192 GiB effective RAM (every 8-128 GiB tier) always
# keep legacy per-chunk mx.clear_cache() handbacks untouched.
PREFILL_SKIP_CACHE_CLEAR_MIN_RAM_BYTES = 192 * 1024**3
# Require at least 32 GiB free above active + cache (or 2x the current chunk
# reserve, whichever is larger) before skipping a pool empty.
PREFILL_SKIP_CACHE_CLEAR_MIN_HEADROOM_BYTES = 32 * 1024**3
# Hard safety ceiling on retained allocator pool bytes even on 512 GiB hosts
# (also bounded by limit // 4).
PREFILL_SKIP_CACHE_CLEAR_MAX_CACHE_BYTES = 64 * 1024**3
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV = frozenset({"0", "false", "no", "off"})


def should_skip_prefill_cache_clear(
    *,
    engine_bytes: int | None,
    limit_bytes: int | None,
    cache_bytes: int,
    chunk_reserve_bytes: int = 0,
    total_ram_bytes: int | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when a per-chunk ``mx.clear_cache()`` can be safely skipped.

    Formula (when ``MTPLX_PREFILL_SKIP_CACHE_CLEAR`` is unset or ``auto``):
    1. ``effective_ram >= 192 GiB`` (total host RAM clamped by ``MTPLX_MEMORY_BUDGET``),
       leaving 8-128 GiB Macs 100% on legacy cache-clearing behavior.
    2. ``limit_bytes - (engine_bytes + cache_bytes) >= max(32 GiB, 2 * chunk_reserve_bytes)``.
    3. ``cache_bytes <= min(64 GiB, limit_bytes // 4)`` so the allocator pool stays bounded.

    Explicit ``MTPLX_PREFILL_SKIP_CACHE_CLEAR=1`` / ``0`` forces skip / clear for
    strict A/B testing while leaving width step-downs and OOM abort guards active.
    """

    source = os.environ if env is None else env
    raw = str(source.get(PREFILL_SKIP_CACHE_CLEAR_ENV) or "").strip().lower()
    if raw in _TRUTHY_ENV:
        return True
    if raw in _FALSY_ENV:
        return False
    if engine_bytes is None or limit_bytes is None or int(limit_bytes) <= 0:
        return False
    ram = total_ram_bytes
    if ram is None:
        from mtplx.generation import _effective_prefill_ram_bytes

        ram = _effective_prefill_ram_bytes()
    if ram is None or int(ram) < PREFILL_SKIP_CACHE_CLEAR_MIN_RAM_BYTES:
        return False
    limit_i = int(limit_bytes)
    held_i = max(0, int(cache_bytes))
    engine_i = max(0, int(engine_bytes))
    free_headroom = limit_i - (engine_i + held_i)
    min_headroom = max(
        PREFILL_SKIP_CACHE_CLEAR_MIN_HEADROOM_BYTES,
        2 * max(0, int(chunk_reserve_bytes)),
    )
    max_cache = min(PREFILL_SKIP_CACHE_CLEAR_MAX_CACHE_BYTES, limit_i // 4)
    return free_headroom >= min_headroom and held_i <= max_cache


class PrefillWidthSteps:
    """A wide read whose chunk width is chosen again at every chunk boundary.

    Before each chunk the widest rung (never wider than the one the request
    was granted) is priced with the guard's own per-chunk reserve against what
    the engine holds at that boundary; the read steps down instead of being
    refused, and the guard is handed the narrower reserve. The buffer pool is
    emptied after each chunk's blocking eval and once when the read ends, so
    decode keeps its own pool. ``receipt`` is the request log's record.
    """

    def __init__(
        self,
        *,
        granted: int,
        rungs: Sequence[int],
        price: Callable[[int], int],
        reading: Callable[[], tuple[int, int] | None],
        guard: Any = None,
    ) -> None:
        self.current = int(granted)
        self.rungs = sorted({int(r) for r in rungs if 0 < int(r) <= int(granted)} | {int(granted)}, reverse=True)
        self._price = price
        self._prices: dict[int, int] = {}
        self._reading = reading
        self._last_reading: tuple[int, int] | None = None
        self.guard = guard
        self.receipt: dict[str, Any] = {
            "granted_chunk_tokens": int(granted),
            "rungs": list(self.rungs),
            "chunks_by_width": {},
            "step_downs": [],
            "pool_empties": 0,
            "pool_empty_skips": 0,
            "pool_emptied_bytes": 0,
            "no_rung_fits": None,
        }

    @property
    def granted(self) -> int:
        return int(self.receipt["granted_chunk_tokens"])

    def price(self, width: int) -> int:
        width = int(width)
        if width not in self._prices:
            self._prices[width] = max(0, int(self._price(width)))
        return self._prices[width]

    def width_before_chunk(self, position: int) -> int:
        """The width the chunk starting at ``position`` runs at."""

        reading = self._reading()
        if reading is not None:
            self._last_reading = (int(reading[0]), int(reading[1]))
        if reading is not None and self.receipt["no_rung_fits"] is None:
            engine, limit = int(reading[0]), int(reading[1])
            width = prefill_width_step(self.rungs, self.current, engine, limit, self.price)
            if width is None:
                # The guard's own check refuses this chunk with today's message.
                width = self.rungs[-1]
                self.receipt["no_rung_fits"] = {
                    "at_token": int(position), "engine_bytes": engine,
                    "limit_bytes": limit, "needed_bytes": self.price(width),
                }
            if width < self.current:
                self.receipt["step_downs"].append({
                    "at_token": int(position),
                    "from_chunk_tokens": int(self.current),
                    "to_chunk_tokens": int(width),
                    "engine_bytes": engine,
                    "limit_bytes": limit,
                    "from_needed_bytes": self.price(self.current),
                    "to_needed_bytes": self.price(width),
                })
                self.current = int(width)
            if self.guard is not None:
                self.guard.chunk_reserve_bytes = self.price(self.current)
        counts = self.receipt["chunks_by_width"]
        counts[str(self.current)] = int(counts.get(str(self.current), 0)) + 1
        return self.current

    def empty_pool(self) -> float:
        """Hand the buffer pool back after a blocking eval; seconds spent.

        Uses the reading cached by ``width_before_chunk`` (never consumes an
        extra reading) to skip redundant ``mx.clear_cache()`` calls on >=192 GiB
        hosts with abundant headroom while keeping 8-128 GiB Macs unchanged.
        """

        import time

        import mlx.core as mx

        started = time.perf_counter()
        held = int(mx.get_cache_memory())
        last = self._last_reading
        reserve = self.price(self.current) if last is not None else 0
        if should_skip_prefill_cache_clear(
            engine_bytes=(last[0] if last is not None else None),
            limit_bytes=(last[1] if last is not None else None),
            cache_bytes=held,
            chunk_reserve_bytes=reserve,
        ):
            self.receipt["pool_empty_skips"] += 1
            return time.perf_counter() - started
        mx.clear_cache()
        self.receipt["pool_empties"] += 1
        self.receipt["pool_emptied_bytes"] += max(0, held - int(mx.get_cache_memory()))
        return time.perf_counter() - started


def make_prefill_width_steps(
    state: Any,
    *,
    prompt_tokens: int,
    granted: int | None,
    rungs: Sequence[int],
    priced: Mapping[str, Any] | None,
    guard: Any,
) -> PrefillWidthSteps | None:
    """The width steps for a read on the wide-chunk lane, or None (switch
    off, no wide rung granted). Rungs: the request's wide rungs up to the one
    it was granted, then the profile's own chunk."""

    if not prefill_width_steps_enabled() or not granted or not rungs:
        return None
    from mtplx.generation import _prefill_chunk_size
    from mtplx.server import openai as srv

    granted = int(granted)

    def price(width: int) -> int:
        if (
            isinstance(priced, Mapping)
            and priced.get("chunk_bytes") is not None
            and priced.get("prefill_chunk_tokens") == width
        ):
            return int(priced["chunk_bytes"])
        return int(
            srv._prefill_chunk_reserve_bytes(
                state, prompt_tokens=prompt_tokens, chunk_tokens=width, priced=None
            )
        )

    return PrefillWidthSteps(
        granted=granted,
        rungs=[*rungs, int(_prefill_chunk_size())],
        price=price,
        reading=getattr(guard, "engine_reading", lambda: None),
        guard=guard,
    )


def settle_wide_prefill_chunk(
    runtime: Any,
    *,
    prompt_tokens: int,
    rungs: Sequence[int],
    pricing: Mapping[str, Any],
    receipt: dict[str, Any] | None = None,
) -> int | None:
    """The family's wide prefill chunk this request runs, for Qwen4-35B also one
    shorter than the profile's own, or None for the profile's own plan.

    The prefill admission prices the wide ``rungs`` with every other width
    after anything it reclaims and settles on the widest that fits: when it
    priced them (``pricing["growth"]``), its choice stands. The choice used
    to be made before the admission by a second bill against live memory, so
    a cold 123K prompt on 2026-09-29 ran at 2,048 rows although 4,096 fitted
    once the admission had freed memory. When the admission priced nothing
    (switched off, no Metal limit, or its own guard failed), the live-memory
    gate decides as it always did.
    """

    from mtplx.generation import _default_lossless_block_drafter_family_name as family_name
    from mtplx.generation import _prefill_chunk_size, qwen4_wide_prefill_chunk_tokens

    settled = pricing.get("growth")
    if not isinstance(settled, Mapping) or "prefill_chunk_tokens" not in settled:
        gate_receipt: dict[str, Any] = {}
        granted_width = qwen4_wide_prefill_chunk_tokens(
            runtime, prompt_tokens=prompt_tokens, receipt=gate_receipt
        )
        if receipt is not None and gate_receipt:
            receipt.update(gate_receipt, decided_by="live_memory_gate")
        return granted_width
    width = settled.get("prefill_chunk_tokens")
    candidates = [int(rung) for rung in rungs]
    granted = width is not None and int(width) in candidates
    if receipt is not None:
        receipt.update(
            wide_chunk_tokens=max(candidates),
            candidate_chunk_tokens=candidates,
            granted=granted,
            granted_chunk_tokens=int(width) if granted else 0,
            growth_bytes=int(settled.get("growth_bytes") or 0),
            decided_by="prefill_admission",
        )
    if not granted:
        from mtplx.demotions import note

        streamed = getattr(getattr(runtime, "model", None), "expert_stream", None)
        lane = "expert_stream_wide_step_refused" if streamed else "qwen4_wide_prefill_chunk_refused"
        note(lane, _WIDE_CHUNK_ADMISSION_REFUSED_REASON)
        # The 35B takes shorter pieces before a refusal (``openai._admission_last_widths``). Every other family reads on in the
        # profile's: Mistral 5 Nano from the SSD would load its missing experts again for each piece.
        shorter = width is not None and int(width) < _prefill_chunk_size(prompt_tokens)
        return int(width) if shorter and family_name(runtime) == "qwen4_moe" else None
    return int(width)


def make_prefill_system_guard(
    state: Any,
    *,
    prompt_tokens: int,
    chunk_tokens: int | None,
    priced: Mapping[str, Any] | None,
    prompt_scoring: bool = False,
    own_session_shed: Any = None,
    include_block_draft_ring: bool = True,
):
    from mtplx.server import openai as srv

    after_forward: dict[str, Any] = {}
    try:
        if prompt_scoring and priced is None:
            priced = prompt_scoring_growth(
                state, prompt_tokens=prompt_tokens, width=chunk_tokens
            )
        reserve = srv._prefill_chunk_reserve_bytes(
            state,
            prompt_tokens=prompt_tokens,
            chunk_tokens=chunk_tokens,
            priced=priced,
            include_block_draft_ring=include_block_draft_ring,
        )
        after_forward = srv._prefill_after_forward_plan(
            state,
            prompt_tokens=prompt_tokens,
            chunk_tokens=chunk_tokens,
            priced=priced,
            include_block_draft_ring=include_block_draft_ring,
        )
        if prompt_scoring:
            # Only completed scoring progress proves the head is finished.
            after_forward = {"after_prefill_reserve_bytes": 0, "forward_rows_bytes": None}
    except Exception as exc:  # noqa: BLE001
        # Keep generation's conservative reservation and visible degraded
        # health if pricing fails. The live guard still checks every chunk.
        from mtplx.memory_plan import RUNTIME_TRANSIENTS_BYTES

        reserve = int(RUNTIME_TRANSIENTS_BYTES)
        srv._note_guard_health(state, where="prefill_chunk_reserve", error=exc)
        event = {
            "action": "prefill_chunk_reserve_error",
            "error": repr(exc),
            "guard_degraded": True,
        }
        srv._record_guard_event(state, event)
        try:
            print("[mtplx] memory guard " + json.dumps(event), flush=True)
        except Exception:
            pass
    else:
        srv._note_guard_health(state, where="prefill_chunk_reserve", error=None)
    priced_growth = priced.get("growth_bytes") if isinstance(priced, Mapping) else None
    return srv._PrefillSystemGuard(
        state,
        chunk_reserve_bytes=reserve,
        own_session_shed=own_session_shed,
        priced_growth_bytes=(
            int(priced_growth) if isinstance(priced_growth, (int, float)) else None
        ),
        **after_forward,
    )


def score_prompt_with_memory_policy(
    state: Any,
    prompt_ids: list[int],
    *,
    top_k: int,
    request_observability: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score under the serving lock with generation's prefill safety policy."""
    from mtplx.generation import prefill_chunk_size_override
    from mtplx.server import openai as srv

    width = prompt_scoring_forward_widths(
        state.runtime, len(prompt_ids), getattr(state.args, "prefill_chunk_tokens", None)
    )[0]
    pricing: dict[str, Any] = {}
    admission = srv._prefill_admission_shed(
        state,
        prompt_ids=prompt_ids,
        session_bank=None,
        session_id=None,
        max_new_tokens=0,
        mtp_depth=0,
        prefill_chunk_tokens=width,
        pricing=pricing,
        prompt_scoring=True,
    )
    if admission is not None:
        if request_observability is not None:
            request_observability["prefill_admission_shed"] = admission
        if admission.get("refused"):
            raise srv._prefill_admission_refusal(state, admission)
        if admission.get("prefill_chunk_tokens") is not None:
            width = int(admission["prefill_chunk_tokens"])
    guard = make_prefill_system_guard(
        state, prompt_tokens=len(prompt_ids), chunk_tokens=width,
        priced=pricing.get("growth"),
        prompt_scoring=True,
    )

    def abort_check() -> bool:
        return srv._pressure_abort_requested(state) or guard()

    try:
        with prefill_chunk_size_override(width):
            scored = srv.score_prompt_logprobs(
                state.runtime, prompt_ids, top_k=top_k,
                abort_check=abort_check, prefill_callback=guard.note_prefill_progress,
            )
        scored["prefill_chunk_tokens"] = width
        return scored
    except srv.PostcommitAbort as abort:
        # The 507 below chains this abort; its traceback holds the scoring
        # frames and their logits (generation's own abort site does the same).
        abort.__traceback__ = None
        if guard.tripped is not None:
            if request_observability is not None:
                request_observability["prefill_system_abort"] = dict(guard.tripped)
            raise srv._prefill_system_abort_exception(state, guard.tripped)
        if srv._pressure_abort_requested(state):
            raise srv._allocation_failure_http_exception(
                state, RuntimeError("sustained critical memory pressure during prompt scoring")
            )
        raise
