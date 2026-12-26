"""Rounds of several Inkling chats, proved before the second chat arrives.

A shared round has a program for the draft, one for each number of chats, and one for the check: for each number
of chats, each size of their banks (whole ``BANK_STEP`` rows) and each way the longest history is split over the
GPU. The engine learns a program from real calls; until then the library serves the round, at about twice the
time and with every chat waiting. Here the idle server makes those calls with stand-in chats of random content
(``mtplx/rehearsal.py``). Nothing is written, and no chat is touched.
"""

from __future__ import annotations

import logging
from functools import partial
from types import SimpleNamespace
from typing import Any, Callable, NamedTuple

import mlx.core as mx
import numpy as np

from mtplx import rehearsal
from mtplx.engine import runtime as engine_runtime

from . import batch_generation as batch
from .cache import cache_arrays, estimate_inkling_batch_kv_bytes, merge_inkling_caches
from .dflash2.model import draft_site
from .dflash2.tree import DraftTree, _compute_ancestor_masks
from .fast import batch_kernels, engine_site
from .fast.state import BANK_STEP

_LOG = logging.getLogger(__name__)

#: Chats at once, in the order people meet them. One is the last of a group: it goes on in the group's banks.
CHATS = (2, 3, 4, 1, 5, 6, 7, 8)
#: Rows of the banks, in the order people meet them: the longest chat, in whole steps.
BANKS = tuple(BANK_STEP * n for n in (1, 2, 4, 3, 5, 6, 7, 8))
#: ... of a first group: short chats, and a coding client's prompt.
OPENING_BANKS = BANKS[0], BANKS[2]
#: Past this many tokens a group of five and more learns its rounds as it writes them.
LONG = 4 * BANK_STEP
#: Calls a program may take to be proved: two recordings, a check, and spares for a held buffer.
CALLS = 8


class Step(NamedTuple):
    chats: int
    bank: int  # rows of the banks
    longest: int  # tokens of the longest chat
    width: int  # rows of each chat in a check


def _opening(step: Step) -> bool:
    return step.chats <= 4 and step.bank in OPENING_BANKS


def _width(rt: Any, chats: int, longest: int) -> int:
    """The rows a round gives each chat (the round's own rule)."""

    slot = SimpleNamespace(remaining=1 << 20, prompt_ids=range(longest), tokens=())
    return batch._choose_batch_dflash2_width(rt.dflash2, [slot] * chats)


def steps(rt: Any, most: int, window: int) -> list[Step]:
    """What to prove for groups of up to ``most`` chats in a context window of ``window`` tokens."""

    plan = []
    for bank in BANKS:
        for chats in CHATS:
            if chats > most or bank - BANK_STEP >= window or (chats > 4 and bank > LONG):
                continue
            width = _width(rt, chats, bank - BANK_STEP + 1)
            ways: dict[int, Step] = {}
            for longest in (*(rows for rows, _ in batch_kernels.BATCH_SPLITS), bank - width):
                if bank - BANK_STEP < longest + width <= bank:  # a chat this long writes in this bank
                    split = batch_kernels._choose_attention_splits(longest, 0, batch_size=chats)
                    ways.setdefault(split, Step(chats, bank, longest, _width(rt, chats, longest)))
            plan += ways.values()
            if chats == 1 and bank == BANKS[0]:  # the last word an answer's limit allows is not drafted
                plan += [step._replace(width=1) for step in ways.values()]
    return sorted(plan, key=lambda step: (not _opening(step), step.chats > 4))


def _compiled(site: Any, call: Callable[[], Any], should_stop: Callable[[], bool]) -> tuple[bool | None, Any]:
    """Call until the engine serves it. (None, _) when a request came."""

    made = None
    for _ in range(CALLS):
        if should_stop():
            return None, made
        before = site().counters["native"]
        made = call()
        if site().counters["native"] > before:
            return True, made
    return False, made


def _chain(first: int, rows: int) -> DraftTree:
    """A draft of ``rows - 1`` words, one after the other."""

    parents = np.arange(-1, rows - 1, dtype=np.int32)
    ones = np.ones(rows, dtype=np.float32)
    return DraftTree(
        tokens=np.arange(first, first + rows, dtype=np.int32), parents=parents, depths=parents + 1,
        ancestor_masks=_compute_ancestor_masks(parents), children_of=[[i + 1] for i in range(rows - 1)] + [[]],
        node_q_cond=ones, node_cal_prob=ones, node_is_copy=np.zeros(rows, dtype=bool))


def _prove(rt: Any, step: Step, should_stop: Callable[[], bool]) -> bool | None:
    """One round of stand-in chats, taken apart so that no chat grows. None: a request came."""

    model, dflash2, taps = rt.model, rt.dflash2, tuple(rt.dflash2.capture_ids)
    alone = engine_site._synthetic_cache(rt, step.longest, step.longest)[: rt.trunk_entries]
    cache = merge_inkling_caches([alone] * step.chats)
    del alone
    batch_kernels.pregrow_fast_batch_kv(cache, step.width, bank_step=BANK_STEP)
    mx.eval(cache_arrays(cache))
    trees = [_chain(1 + chat, step.width) for chat in range(step.chats)]

    def check() -> tuple:
        made = batch_kernels.batch_tree_verify_step(model, trees, cache, capture_ids=taps)
        mx.eval(made[0], *made[1])
        return made

    checked, made = _compiled(lambda: batch_kernels.batch_tree_verify_site(model), check, should_stop)
    if checked is None or step.width == 1:
        return checked
    batch.verify_unfiltered_batch(
        trees, made[0], rngs=[np.random.default_rng(0) for _ in trees], stop_token_ids=[()] * step.chats,
        remainings=[step.width] * step.chats)
    ctxs = [dflash2.make_context() for _ in range(step.chats)]
    batch_kernels.batch_tree_commit_step(
        cache, made[1], made[2], [[0]] * step.chats, dflash2=dflash2, dflash_ctxs=ctxs)
    drafted, _ = _compiled(
        lambda: draft_site(dflash2.drafter),
        lambda: batch._draft_lattices_batch(
            dflash2, model.embed_tokens, model.unembed, range(1, 1 + step.chats), ctxs, max_positions=step.width - 1),
        should_stop)
    return None if drafted is None else checked and drafted


def run(state: Any, should_stop: Callable[[], bool], room: Callable[[Any], int], *, opening: bool = False) -> bool:
    """The server's idle step. True once every round is proved, or when there is nothing to prove here.

    ``room(state)`` is the memory a stand-in chat may take on this Mac now. ``opening``: only a first group's."""

    service, rt = getattr(state, "inkling_mtp_batch_service", None), state.runtime
    if (
        service is None
        or getattr(rt, "dflash2", None) is None
        or not (batch.batch_dflash2_enabled() and batch.batch_native_replay_enabled())
        or not (batch.batch_fast_verify_enabled() and engine_runtime.enabled())
    ):
        return True
    if service.unproved is None:
        window = int(getattr(state, "context_window", 0) or 0) or BANKS[-1]
        service.unproved = steps(rt, service.decode_batch_max, window)
    while service.unproved and (not opening or _opening(service.unproved[0])):
        step = service.unproved[0]
        need = estimate_inkling_batch_kv_bytes(rt, [step.longest] * step.chats, decode_headroom_tokens=BANK_STEP)
        if need["total_peak_delta_bytes"] <= room(state):
            with state.lock, rehearsal.rehearsing(step.longest):
                proved = _prove(rt, step, should_stop)
            mx.clear_cache()  # no two steps have banks of the same size
            if proved is None:
                return False
            if not proved:
                _LOG.warning("Rounds of %d Inkling chats in banks of %d rows: not proved ahead", step.chats, step.bank)
        service.unproved.pop(0)
    engine_runtime.release_idle_temporaries()
    return True


def add(room: Callable[[Any], int]) -> None:
    """Put the plan into the server's idle steps. A first group's part comes before the sizes a chat alone grows
    through (``rehearsal.Step``): coding clients send out their first agents seconds after a start."""

    rehearsal.add("a first group of Inkling chats", 5, partial(run, room=room, opening=True))
    rehearsal.add("several Inkling chats", 20, partial(run, room=room))
