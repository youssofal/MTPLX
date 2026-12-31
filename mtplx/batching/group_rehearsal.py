# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rounds of several agents, proved before the second agent arrives.

A shared round is a compiled step of its own for each number of agents, each number of
drafts and each doubling of the longest chat. The first group on a fresh server used to
pay for those steps while everybody waited. Here the idle server runs the same rounds
with invented agents (``mtplx/rehearsal.py``), so a real group finds its steps ready.

A server that is never idle proves nothing, and a second chat may open while the first one writes.
Beside it, that chat is a group of one: the two steps such a group begins with, for a short and for a
long chat, are proved before the server is ready (``before_ready``). On a version's first start macOS
has yet to build the kernels of all the others, which used to take seconds with everybody waiting. So
that start also traces the steps of up to four agents, and macOS builds them beside the running server.

The agents share one short invented prompt. A long chat is laid out by naming the same
page of it again and again, so a rehearsal holds one small page pool, whatever length it
stands for, and touches nothing of the live group.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace
from typing import Any, Callable, NamedTuple

import mlx.core as mx

from .. import rehearsal
from ..attention_context import attention_phase
from ..backends.family_settings import QSA_MTP_HISTORY_AUTO_WINDOW_TOKENS
from ..engine import runtime as engine_runtime
from ..sampling import SamplerConfig
from . import qwen4_mtp
from .mtp_group_planner import PLAIN_FROM_STREAMS, most_drafts

_LOG = logging.getLogger(__name__)

NAME, ORDER = "several agents", 20
#: A step of the idle plan that comes before the sizes a lone chat creeps up through: coding clients send out their
#: first agents seconds after the start, up to five of them. They begin with 8,000 tokens or more, and the files
#: they read take them past 16,384 within a minute.
OPENING_NAME, OPENING_ORDER, OPENING_AGENTS, OPENING_CHATS = "a first group", 5, 5, (16_384, 32_768)
#: Tokens of the longest chat a step serves, in the order people meet them: up to 2,048 the whole
#: chat is read, then the page table doubles (``qwen4_exp._bucket_max_pages``).
CHATS = (16_384, 2_048, 32_768, 65_536, 131_072, 262_144)
#: Past this a group finds only its first pick ready, after everybody else's.
LONG = 65_536
#: One agent is the last of a group: it goes on in the group's pages.
AGENTS = (2, 4, 1, 3, 5, 6, 8, 7)
#: Groups too wide to draft write plainly, padded to these sizes.
PLAIN = tuple(n for n in qwen4_mtp.AR_BATCH_BUCKETS if PLAIN_FROM_STREAMS <= n <= 32)
#: Rounds a step may take to be proved: two recordings, a check, and spares for a held buffer.
ROUNDS = 8
#: Kernels that were new to macOS during a start, from which it counts as this version's first.
NEW_KERNELS = 8
#: Seconds the proof before ready may take on a later start and on a first one, which builds the kernels it needs.
BEFORE_READY_S = 2.0, 8.0
_PROMPT = 300  # one full page to name again, and a tail to write in


class _Stage:
    """Stands in for the server's group driver: its steps, an invented group, nothing learned from it."""

    ar_batched_steps = mtp_batched_steps = 0

    def __init__(self, driver: Any, cache: list[Any], head: list[Any]) -> None:
        self.lm, self.state = driver.lm, driver.state
        self._active_cache, self._active_mtp_cache = cache, head
        self._batch_mtp_runner = qwen4_mtp.runner_of(driver)
        self._maybe_extend_hc_verify_width = driver._maybe_extend_hc_verify_width

    def _observe_mtp_planner_locked(self, *_: Any, **__: Any) -> None:
        pass


def _agent(driver: Any) -> tuple[list[Any], list[Any], mx.array]:
    """One invented agent as its prompt leaves it: context, draft history and last hidden state."""

    from ..models.qwen4_exp import qwen4_cache_arrays

    lm = driver.lm
    ids = mx.array([rehearsal.invented_tokens(_PROMPT)], dtype=mx.int32) % int(lm.args.vocab_size)
    cache, head = driver.model.make_cache(), driver.model.make_mtp_cache()
    with attention_phase("prefill"):
        _, wide = lm(ids, cache=cache, return_hidden=True, emit_logits=False)
        lm.mtp.fuse_and_run_history(wide[:, :-1], lm.model.embed_tokens(ids[:, 1:]), head)
    last = mx.contiguous(wide[:, -1:])
    made = [last, *(a for entry in (*cache, *head) for a in qwen4_cache_arrays(entry))]
    qwen4_mtp.build_kernels(qwen4_mtp.runner_of(driver).native, made)
    mx.eval(made)
    return cache, head, last


class Step(NamedTuple):
    chat: int  # tokens of the longest chat it serves
    agents: int
    drafts: int
    all_words: bool = False  # they write in a script that takes the group's drafts back to the whole vocabulary
    recent: bool = False  # their prompts were past 131,072 tokens: the drafts look back over the last 8,192


def _group(driver: Any, agent: tuple, step: Step, sampler: SamplerConfig) -> tuple[_Stage, tuple, tuple]:
    """Copies of the invented agent in one page pool, their chats just inside the length ``step`` serves."""

    from ..models.qwen4_exp import merge_qwen4_caches

    chat, agents = step.chat, step.agents
    *caches, wide = agent
    trunk, head = (merge_qwen4_caches([one] * agents, paged=True) for one in caches)
    for entries, tokens in (trunk, chat), (head, QSA_MTP_HISTORY_AUTO_WINDOW_TOKENS if step.recent else chat):
        for entry in entries:
            if getattr(entry, "is_paged", False) and chat > 2_048:
                entry.repeat_first_page(tokens // entry.page_size - 2)
    stops = driver._resolve_stop_ids(SimpleNamespace(metadata={}))
    token = rehearsal.invented_tokens(_PROMPT + 1)[-1] % int(driver.lm.args.vocab_size)
    slots = tuple(
        SimpleNamespace(
            slot_id=i, prompt_ids=(), metadata={"sampler": sampler}, rng=SimpleNamespace(seed=i), rope_delta=0,
            tokens_generated=1, max_tokens=1 << 20, decode_rounds_run=1, cancel_event=None, reserved_tokens=chat)
        for i in range(agents)
    )
    states = tuple(
        SimpleNamespace(slot_id=i, extra=dict(
            pending_token=token, pending_token_emitted=True, pending_widened=wide, stop_token_ids=stops,
            draft_vocabulary=SimpleNamespace(full=step.all_words)))
        for i in range(agents)
    )
    return _Stage(driver, trunk, head), states, slots


def _prove(stage: _Stage, states: tuple, slots: tuple, drafts: int, should_stop: Callable[[], bool]) -> bool | None:
    """Run rounds with ``drafts`` drafts an agent until one is served compiled. None: a request came."""

    for _ in range(ROUNDS):
        if should_stop():
            return None
        receipt = slots[0].metadata["qwen4_mtp_receipt"] = {}
        if qwen4_mtp.decode(stage, states, slots, drafts) is None:
            return False
        if receipt.get("verify_replay") and (receipt.get("draft_replay") or not drafts):
            return True
    return False


def _check_experts(state: Any, rows: int, should_stop: Callable[[], bool]) -> bool:
    """Put the expert step through its check at a size the load does not prove, a layer at a time. False: a request
    came. It waits for one layer at most, and the next call goes on with the rest."""

    from ..kernels.moe_grouped_verify import PIECE
    from ..runtime import extend_qwen4_moe_grouped_verify

    runtime = getattr(state, "runtime", None)
    if runtime is None or rows <= PIECE:
        return True
    report = extend_qwen4_moe_grouped_verify(runtime, (rows,), should_stop=should_stop)
    return not (report or {}).get("stopped")


def _opening(step: Step) -> bool:
    return step.chat in OPENING_CHATS and step.agents <= OPENING_AGENTS


def steps(planner: Any, drafts: int) -> list[Step]:
    """What to prove: what the first agents pick, what any fresh group picks, the depths it may move to, wide
    groups, then the first picks once more with drafts from the whole vocabulary."""

    most = {n: min(drafts, most_drafts(n)) for n in AGENTS}
    first = {n: planner.choose_depth(n, most[n], min_depth=1, mode_key="sampled") for n in AGENTS}
    # Alone, an agent also writes without a draft: the last word its limit allows.
    plan = [Step(chat, n, d, recent=recent) for chat in CHATS for recent in (False, True)[: 1 + (chat > 2 * LONG)]
            for n in AGENTS for d in range(min(1, n - 1), most[n] + 1) if chat <= LONG or d in (0, first[n])]
    plan.sort(key=lambda s: (s.drafts != first[s.agents], not _opening(s), s.chat > LONG, s.agents > 4))
    return plan + [Step(CHATS[0], n, 0) for n in PLAIN] + [Step(CHATS[0], n, first[n], all_words=True) for n in AGENTS]


def _lane(state: Any) -> tuple[Any, Any, int, int, SamplerConfig] | None:
    """(driver, runner, lanes, context window, sampler), or None when there is nothing to prove here."""

    adapter = getattr(state, "v3_scheduler", None)
    driver = getattr(getattr(getattr(adapter, "scheduler", None), "hooks", None), "qwen4_driver", None)
    if driver is None or not driver._has_mtp():
        return None
    if getattr(getattr(getattr(state, "runtime", None), "model", None), "expert_stream", None) is not None:
        return None  # experts from the SSD: one chat at a time
    runner = qwen4_mtp.runner_of(driver)
    if runner.disabled:
        return None
    args = state.args
    sampler = SamplerConfig(  # what a request gets that names no sampler of its own
        temperature=float(args.temperature), top_p=float(args.top_p), top_k=int(args.top_k),
        min_p=float(getattr(args, "min_p", None) or 0.0),
        presence_penalty=float(getattr(args, "default_presence_penalty", None) or 0.0),
        frequency_penalty=float(getattr(args, "default_frequency_penalty", None) or 0.0))
    window = int(getattr(state, "context_window", 0) or 0) or CHATS[-1]
    return driver, runner, int(getattr(adapter, "max_lanes", 1) or 1), window, sampler


def _first_start(runner: Any) -> bool:
    """Whether macOS had to build this version's kernels at this start, whoever asked. It keeps them for the next one."""

    return runner.native.side_by_side_count()["new_to_mac"] >= NEW_KERNELS


def before_ready(state: Any) -> None:
    """Prove what a second chat needs beside a writing one; on a version's first start, name the other groups' kernels."""

    lane = _lane(state)
    if lane is None:
        return
    driver, runner, lanes, window, sampler = lane
    new = _first_start(runner)
    until = time.monotonic() + BEFORE_READY_S[new]
    agent = _agent(driver)
    first = [s for s in steps(driver.mtp_planner, int(getattr(state.args, "depth", None) or 3))
             if s.chat in CHATS[:2] and s.chat <= window and s.agents <= min(4, lanes) and not s.all_words]
    for step in first if new else ():
        with rehearsal.rehearsing(step.chat):
            qwen4_mtp.name(*_group(driver, agent, step, sampler), step.drafts)
    for step in [s for s in first if s.agents == 1][:2]:  # what it picks at either length
        with rehearsal.rehearsing(step.chat):
            _prove(*_group(driver, agent, step, sampler), step.drafts, lambda: time.monotonic() > until)
    runner.programs.clear()


def _build_kernels(runner: Any, group: tuple, drafts: int, should_stop: Callable[[], bool]) -> bool:
    """Have macOS build what this step needs while the model's thread stays free for a request. False: one came."""

    qwen4_mtp.name(*group, drafts)
    while not runner.native.side_by_side_done(0.05):
        if should_stop():
            return False
    return True


def run_opening(state: Any, should_stop: Callable[[], bool]) -> bool:
    """The idle step for the first agents after a start: ``run`` goes on with the rest."""

    return run(state, should_stop, opening=True)


def run(state: Any, should_stop: Callable[[], bool], *, opening: bool = False) -> bool:
    """The server's idle step. True once every step is proved, or when there is nothing to prove here."""

    lane = _lane(state)
    if lane is None:
        return True
    driver, runner, lanes, window, sampler = lane
    if runner.unproved is None:
        plan = steps(driver.mtp_planner, int(getattr(state.args, "depth", None) or 3))
        runner.unproved = [  # (a size serves the chats from half of it up)
            s for s in plan
            if s.agents <= lanes and s.chat < 2 * window and (runner.short_head is not None or not s.all_words)]
    agent = None
    while runner.unproved and (not opening or _opening(runner.unproved[0])):
        step = runner.unproved[0]
        if not _check_experts(state, step.agents * (1 + step.drafts), should_stop) or should_stop():
            return False
        agent = agent or _agent(driver)
        with rehearsal.rehearsing(step.chat):
            if _first_start(runner) and not _build_kernels(
                runner, _group(driver, agent, step, sampler), step.drafts, should_stop
            ):
                return False
            proved = _prove(*_group(driver, agent, step, sampler), step.drafts, should_stop)
        if proved is None:
            return False
        runner.unproved.pop(0)
        runner.programs.clear()  # the engine has the step: the graph it was recorded from is only weight
        mx.clear_cache()  # no two steps have arrays of the same size, so none would be used again
        if not proved:
            _LOG.warning("Rounds of %d agents with %d drafts each, chats up to %d tokens: not proved ahead",
                         step.agents, step.drafts, step.chat)
    if opening:
        return True
    if agent is not None:
        del agent
        engine_runtime.release_idle_temporaries()  # room for 32 agents, more than anybody here needs
        mx.clear_cache()
    # A group too large to rehearse at least finds its size checked.
    larger = [n for n in qwen4_mtp.AR_BATCH_BUCKETS if PLAIN[-1] < n <= qwen4_mtp.ar_batch_bucket(lanes)]
    return all(_check_experts(state, n, should_stop) for n in larger)
