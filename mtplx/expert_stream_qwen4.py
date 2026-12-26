# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next's experts from the SSD: the layers' side of ``mtplx.expert_stream``.

A layer routes after its attention, on what that attention wrote, so its picks are
known only when the GPU could start on them. A round (up to 32 rows) hands them to the
native service inside its command buffer and waits there for the ones that are missing.

A prompt goes through a layer's experts in groups, with the kernels a whole model's
prompt runs on. MLX has two ways to multiply routed rows, by matrix from four rows an
expert on and row by row below, and they round differently. The whole pass decides which
one it is, never a group: that keeps every bit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .compile_state import in_compiled_step_body
from .expert_stream import _MAX_PICKS, ExpertStream, ExpertTable, LayerExperts


class _Products(NamedTuple):
    """How the groups of one prompt pass multiply."""

    module: Any  # the layer's switch block: bits, group size
    weights: Optional[mx.array]  # routing weight of every pick, where they go in ahead of the down product
    matrix: bool


# What a layer adds to a round, in milliseconds on an M5 Max: the question to the reader, the SSD's
# first bytes, and each expert after that. Only their proportions matter.
_ASK, _FIRST, _EACH = 0.10, 0.22, 0.25
# A copied passage is checked 17 rows at a time, and each row could pick ten experts of its own. With
# recorded picks this floor costs nothing; one for 25 rows (250 places) costs 2 to 3% of the speed.
_COPIED, _FLOOR = 16, 176


def _share_by_wait(average: int, use_file: Path) -> list[int]:
    """Slots for every layer, ``average`` in the mean, for the least expected waiting.

    A layer that lacks a single expert asks the reader every round, and here nothing hides the
    question. So with many slots some layers get all of their experts and never ask. No layer has
    fewer than the widest compiled check may need.
    """

    use = -np.sort(-np.load(use_file).astype(np.float32), axis=1)
    layers, experts, step = *use.shape, 8
    sizes = np.arange(min(_FLOOR, average // step * step), experts + 1, step)
    missed = use.sum(1, keepdims=True) - np.cumsum(np.pad(use, ((0, 0), (1, 0))), axis=1)[:, sizes]
    wait = np.where(sizes == experts, 0, _ASK + _FIRST * (1 - np.exp(-missed)) + _EACH * missed)
    room = layers * average // step
    least, picked = np.zeros(room + 1), np.zeros((layers, room + 1), np.int64)
    for layer in range(layers):  # the least waiting of the layers so far, for every number of slots
        so_far = np.full(room + 1, np.inf)
        for size, taken in enumerate(sizes[sizes <= room * step] // step):
            total = least[: room + 1 - taken] + wait[layer, size]
            better = total < so_far[taken:]
            so_far[taken:][better] = total[better]
            picked[layer, taken:][better] = size
        least = so_far
    slots, left = [], int(np.argmin(least))
    for layer in reversed(range(layers)):
        slots.append(int(sizes[picked[layer, left]]))
        left -= slots[-1] // step
    return slots[::-1]


class RoutedStream(ExpertStream):
    """The streamed experts of a loaded Flash-Next."""

    share = staticmethod(_share_by_wait)
    reads_ahead, awake, named, copied_words = 3, True, 10, _COPIED

    def __init__(self, table: ExpertTable, slots: Sequence[int], **how: Any) -> None:
        super().__init__(table, slots, **how)
        asking = [index for index, count in enumerate(self.slots) if count < table.experts]
        self.first, self.last = asking[0], asking[-1]
        self.newest: Optional[RoutedExperts] = None

    def prompt_rows(self) -> int:
        """Every pass reads nearly all the missing experts once, however few tokens it carries, so it carries
        as many as the whole model takes at once on tensor units, on every Mac."""

        return 4096

    def layer(self, layer: int) -> Optional["RoutedExperts"]:
        """None for a layer that has all of its experts: it runs as the whole model's does."""

        index = self.table.sublayers.index(layer)
        if self.slots[index] == self.table.experts:
            return None
        before, self.newest = self.newest, RoutedExperts(self, index)
        if before is not None:
            before.follower = self.newest
        return self.newest


class RoutedExperts(LayerExperts):
    """One layer's view of the stream; its switch block and round kernels call it."""

    def __init__(self, stream: RoutedStream, index: int) -> None:
        super().__init__(stream, index)
        self.is_first, self.is_last = index == stream.first, index == stream.last
        # The decoder layer that follows, when it asks too: its router names what to read ahead.
        self.after: Any = None

    def serves_round(self, picks: int) -> bool:
        """Whether so many picks go through the native service: they may all differ and need a slot each."""

        return picks <= min(_MAX_PICKS, self.slots)

    def place(
        self, jobs: mx.array, picks: mx.array, likely_next: Optional[mx.array] = None
    ) -> tuple[mx.array, mx.array]:
        """The slots of a round's experts, once all of them are in memory.

        ``jobs``: the kernels' list of experts, each once. ``picks``: by row and rank.
        ``likely_next``: the next layer's probable picks, best first. The GPU works them out between
        the question and the wait, which hides the answer, and their reads follow this layer's.
        """

        if self.is_first and not in_compiled_step_body():
            self.stream.settle()
        flat = picks.reshape(-1)
        bank, nobody, meanwhile = self.stream.bank, self.stream.nobody[: flat.shape[0]], ()
        asked = bank.ask(self.index, jobs, flat, nobody)
        if likely_next is not None:
            named = likely_next.reshape(-1)
            meanwhile = (bank.ask(len(self.stream.slots) + self.index + 1, named, named, nobody),)
        slots = mx.view(bank.take(self.index, asked, *meanwhile), mx.uint32)
        return slots[0], slots[1].reshape(picks.shape)

    def ran(self, out: mx.array) -> mx.array:
        """``out`` of a round that MLX runs: the slots it read stay until the GPU has it."""

        if not in_compiled_step_body():
            self.stream.running.append(out)
            if self.is_last:  # its mail is read before a compiled round overwrites it
                mx.async_eval(self.stream.running)
        return out

    def prompt(self, module: Any, x: mx.array, ids: mx.array, scores: Optional[mx.array]) -> tuple[mx.array, mx.array]:
        """``_FusedGateUpSwitchGLU.sorted_experts`` from slots: outputs, and where each pick's lies."""

        if self.is_first:
            self.stream.settle()
        ids, order = self._sorted(ids.reshape(-1, ids.shape[-1]))
        matrix = ids.size >= max(16, 4 * self.stream.table.experts)
        products = _Products(module, None if scores is None else scores.reshape(-1), matrix)
        return self._wide([(x.reshape(-1, x.shape[-1]),)], ids, order, products)

    def _group(self, z, picks, top_k, offsets, arrays, settings: _Products) -> mx.array:
        module, weights, matrix = settings
        rows = mx.array((picks // top_k).astype(np.uint32))
        idx = mx.array(np.repeat(np.arange(len(offsets) - 1, dtype=np.uint32), np.diff(offsets)))
        up, down = arrays[:3], arrays[3:]
        dn = module.down_proj
        one = {"group_size": module.group_size, "bits": module.bits}
        two = {"group_size": dn.group_size, "bits": dn.bits}
        # One size for every layer's own slots, however many it has: the kernels are built for it.
        places = len(offsets) - 1 if arrays is self.stream.stage else self.stream.table.experts
        if matrix:
            from .kernels.prefill_moe_tiles import product

            h = product(z[:, None], rows, up, idx, experts=places, paired=True, **one)
        else:
            h = mx.gather_qmm(z[rows][:, None], *up, rhs_indices=idx, transpose=True, **one)
            gate, value = mx.split(h, 2, axis=-1)
            h = nn.silu(gate) * value
        if weights is not None:
            by_pick = weights[mx.array(picks.astype(np.uint32))].reshape(-1, 1, 1)
            h = (h.astype(by_pick.dtype) * by_pick).astype(z.dtype)
        if matrix:
            return product(h, None, down, idx, experts=places, paired=False, **two).reshape(len(picks), -1)
        return mx.gather_qmm(h, *down, rhs_indices=idx, transpose=True, **two).reshape(len(picks), -1)
