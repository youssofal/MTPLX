"""A chat at rest reaches the SSD while the engine works for others.

Hashing and writing a long chat takes seconds of processor work. All of it used to run on the model's thread, so only
while that thread had nothing else to do: a chat that waited 22 minutes for its five agents never got there, memory ran
short, and 91,375 tokens were read again (25 December 2026). The one thing the writer needs that thread for is the rows.
:class:`ChatSave` does the work on a thread of its own and asks for them one layer at a time. The model's thread answers
between two rounds with a copy, a millisecond or two (:meth:`ChatSave.answer`), and nothing of the chat stays held:
whoever writes into its buffers next finds them his.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Any, Callable

import mlx.core as mx
import numpy as np

from mtplx.cache_state import CacheSnapshot

from .codec import ColdEncodeInterrupted, HostTensor

#: A chat nobody has used for this long is written while the engine works for others. An agent between two turns is
#: back within a second or two, and each of its states would be written for nothing.
REST_S = 10.0

#: Layers are copied together until they make up this much: a millisecond or two of the GPU, whatever the model.
PART_NBYTES = 256 << 20

_BITS = {1: mx.uint8, 2: mx.uint16, 4: mx.uint32, 8: mx.uint64}


def _nbytes(tree: Any) -> int:
    if isinstance(tree, dict):
        return sum(map(_nbytes, tree.values()))
    if isinstance(tree, (list, tuple)):
        return sum(map(_nbytes, tree))
    return int(getattr(tree, "nbytes", 0) or 0)


def _copy(node: Any, copies: list[HostTensor]) -> Any:
    if isinstance(node, mx.array):
        bits = mx.view(node, _BITS[node.dtype.size])
        copies.append(HostTensor(str(node.dtype).removeprefix("mlx.core."), bits + mx.zeros((), bits.dtype)))
        return copies[-1]
    if hasattr(type(node), "state_for_writing"):  # a layer in its group's pages, or one that had to leave them
        return _copy((node.copy_out() if hasattr(node, "copy_out") else node).state, copies)
    if isinstance(node, dict):
        return {key: _copy(item, copies) for key, item in node.items()}
    if isinstance(node, (list, tuple)):
        items = [_copy(item, copies) for item in node]
        return items if isinstance(node, list) else tuple(items)
    return node


def in_host_memory(tree: Any) -> Any:
    """``tree`` with every tensor copied into host memory of its own, in one wait for the GPU. A copy is gone with its
    last reader: nothing here may hold on to it until Python's collector comes by."""

    copies: list[HostTensor] = []
    copied = _copy(tree, copies)
    mx.eval([tensor.bits for tensor in copies])
    for tensor in copies:
        tensor.bits = np.asarray(tensor.bits, order="C")
    return copied


def point_for_writing(entry: Any, position: int, point: CacheSnapshot, trunk: CacheSnapshot) -> CacheSnapshot:
    """``point`` as the SSD gets it. At the chat's end it is the state the chat has now (``trunk``), and its copy is only
    planned, for when the chat goes on. Read there, the copy would be made: 64 MB on the 35B for every chat that rests."""

    if position != len(entry.token_ids) or len(trunk.states) != len(point.states):
        return point
    return replace(point, states=tuple(None if state is None else own for own, state in zip(trunk.states, point.states)))


class _Part:
    """A part of the chat that is copied in one go. The writer takes its pieces one after the other."""

    def __init__(self, save: ChatSave, read: Callable[..., dict[Any, Any]]) -> None:
        self._save, self._read, self._pieces = save, read, None

    def loan(self, key: Any, piece: Any = True) -> Any:
        """What stands for a piece in the tree the writer walks. None for one the chat does not have."""

        return None if piece is None else _Loan(self, key)

    def take(self, key: Any) -> Any:
        if self._pieces is None:
            self._pieces = self._save._ask(self._read)
        return self._pieces.pop(key)


class _Loan:
    __slots__ = ("part", "key")

    def __init__(self, part: _Part, key: Any) -> None:
        self.part, self.key = part, key

    def state_for_writing(self) -> Any:
        return self.part.take(self.key)


class ChatSave:
    """One chat on its way to the SSD. Made and answered on the model's thread, written on a thread of its own."""

    def __init__(
        self,
        entry: Any,
        *,
        tier: Any,
        states: Callable[[], tuple[CacheSnapshot, CacheSnapshot | None] | None],
        wake: Callable[[], None],
        capabilities: list[str],
    ) -> None:
        self.entry = entry
        self.done = False
        #: True: on the SSD. False: the tier refused it. None: its next turn took it first.
        self.stored: bool | None = None
        self.error: Exception | None = None
        self._tier, self._states, self._wake = tier, states, wake
        self._turn = threading.Condition()
        self._question: Callable[..., dict[Any, Any]] | None = None
        self._reply: Any = None
        self._given_up = False
        self._thread = threading.Thread(
            target=self._write, args=(self._on_loan(), capabilities), name="mtplx-chat-save", daemon=True
        )
        self._thread.start()

    # ---- on the model's thread

    def answer(self) -> None:
        """Copy what the writer waits for, if it waits."""

        question, self._question = self._question, None
        if question is None:
            return
        try:
            reply = in_host_memory(question(*self._now()))
        except Exception as error:  # noqa: BLE001 - it ends the save, not the round that comes next
            reply = error.with_traceback(None)
        with self._turn:
            self._reply = reply
            self._turn.notify_all()

    def _now(self) -> tuple[CacheSnapshot, CacheSnapshot | None]:
        states = self._states()
        if states is None:  # its next turn has taken it
            raise ColdEncodeInterrupted()
        return states

    def _on_loan(self) -> Any:
        """The entry as the writer sees it: in the place of every tensor a loan, asked for when its turn comes."""

        entry = self.entry
        trunk, draft = self._now()
        aux = {position: state for position, state in entry.boundary_aux_state.items() if state}
        rest = _Part(
            self,
            lambda *_: {
                "logits": entry.logits,
                "hidden": entry.hidden,
                **{("aux", position): state for position, state in aux.items()},
            },
        )
        boundaries = []
        for position, snapshot, hidden in entry.gdn_boundaries:
            record = _Part(
                self,
                lambda trunk, _draft, position=position, point=snapshot, hidden=hidden: {
                    "states": point_for_writing(entry, position, point, trunk).states, "hidden": hidden
                },
            )
            boundaries.append(
                (
                    position,
                    CacheSnapshot(states=record.loan("states"), meta_states=in_host_memory(snapshot.meta_states)),
                    record.loan("hidden", hidden),
                )
            )
        return replace(
            entry,
            cache_snapshot=self._layers_on_loan(trunk, lambda trunk, _draft: trunk),
            mtp_history_snapshot=draft and self._layers_on_loan(draft, lambda _trunk, draft: draft),
            logits=rest.loan("logits", entry.logits),
            hidden=rest.loan("hidden", entry.hidden),
            gdn_boundaries=boundaries,
            boundary_aux_state={position: rest.loan(("aux", position)) for position in aux},
            nbytes=int(entry.whole_nbytes or entry.oversized_nbytes),
            live_ref_only=False,
            cache_ref=None,
            mtp_history_cache_ref=None,
        )

    def _layers_on_loan(self, snapshot: CacheSnapshot, find: Callable[..., CacheSnapshot]) -> CacheSnapshot:
        loans, room = [], -1
        for index, state in enumerate(snapshot.states):
            if (size := _nbytes(state)) > room:
                layers: list[int] = []
                part = _Part(self, lambda *now, layers=layers: {i: find(*now).states[i] for i in layers})
                room = PART_NBYTES
            layers.append(index)
            room -= size
            loans.append(part.loan(index, state))
        return CacheSnapshot(states=tuple(loans), meta_states=in_host_memory(snapshot.meta_states))

    # ---- from any thread

    @property
    def waits(self) -> bool:
        return self._question is not None

    def give_up(self) -> None:
        self._given_up = True

    def join(self, timeout_s: float) -> bool:
        self._thread.join(timeout=max(0.0, timeout_s))
        return self.done

    # ---- on the writer's thread

    def _ask(self, question: Callable[..., dict[Any, Any]]) -> dict[Any, Any]:
        self._question = question
        self._wake()  # an engine with nothing to do answers now, a busy one between two rounds
        with self._turn:
            while self._reply is None:
                if self._stopped():
                    raise ColdEncodeInterrupted()
                self._turn.wait(0.25)
            reply, self._reply = self._reply, None
        if isinstance(reply, Exception):
            try:
                raise reply
            finally:
                # An error holds the calls it went through and they hold the chat: a circle through this name kept a
                # chat that had long left in memory until Python's collector came by.
                del reply
        return reply

    def _stopped(self) -> bool:
        return self._given_up or self._tier._stop.is_set()

    def _write(self, on_loan: Any, capabilities: list[str]) -> None:
        try:
            self.stored = bool(
                self._tier.spill_entry(on_loan, capabilities=capabilities, raise_on_yield=True, stop=self._stopped)
            )
        except ColdEncodeInterrupted:
            pass  # what is written stays, and the chat's next state goes on from there
        except Exception as error:  # noqa: BLE001 - the bank reports it
            self.stored, self.error = False, error
        finally:
            self.done = True
            self._wake()
