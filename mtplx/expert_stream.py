# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run Mistral 5 Nano on Macs that cannot hold all of its experts.

Nano's weights are nine tenths experts: 28 layers of 512, ten picked per token.
A streamed model keeps some of them in memory, more in layers that spread their
picks widely, and reads the rest from the pack's own files as they are picked. The expert kernels are the
resident model's, handed slot numbers for expert numbers, so the answer is bit
for bit the same.

Decode (up to 32 rows): the layer routes before its attention, the reads run
behind the attention, and the native service (``native/engine/expert_stream.mm``)
answers inside the round's one command buffer. No Python runs per round.

Prompts touch nearly every expert, so a wide pass goes through a layer's experts
in groups: first those already in memory, then the missing ones, each group read
while the GPU works on the one before.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Any, NamedTuple, Optional, Sequence

import mlx.core as mx
import numpy as np

from .engine import runtime as _engine
from .kernels import nemochonk_moe as _moe

PARTS = (("w1", "weight"), ("w1", "weight_scale"), ("w2", "weight"), ("w2", "weight_scale"))
# How much of an expert's use count survives a round. Best of six on recorded
# coding and prose answers at every slot count from 25% to 80%.
KEEP = 0.98
# Experts read per step of a wide prompt pass.
GROUP = 48
_MAX_PICKS = 320  # one turn of the native service
_EXPERT = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")
# How often one round of ordinary text uses each expert, [layer, expert]. All tiers
# carry the same experts, so one table serves them.
_USE_FILE = Path(__file__).parent / "data" / "nano_expert_use.npy"


class ExpertTable(NamedTuple):
    """Where every trunk expert lies in a pack's files."""

    sublayers: list[int]
    experts: int
    part_bytes: list[int]
    part_shapes: list[tuple[int, ...]]
    files: list[str]
    file_of: np.ndarray  # [layer, expert, part]
    offset_of: np.ndarray

    @property
    def expert_bytes(self) -> int:
        return sum(self.part_bytes)


def read_table(shards: list[Path]) -> ExpertTable:
    """Read the safetensors headers of ``shards``; no weight is touched."""

    found: dict[tuple[int, int, int], tuple[int, int, int, tuple[int, ...]]] = {}
    for number, shard in enumerate(shards):
        with open(shard, "rb") as handle:
            length = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(length))
        for key, row in header.items():
            match = _EXPERT.match(key)
            if match:
                part = PARTS.index((match[3], match[4]))
                begin, end = row["data_offsets"]
                found[int(match[1]), int(match[2]), part] = (
                    number, 8 + length + begin, end - begin, tuple(row["shape"])
                )
    layers = sorted({layer for layer, _expert, _part in found})
    experts = 1 + max((expert for _layer, expert, _part in found), default=-1)
    if len(found) != len(layers) * experts * len(PARTS) or not layers:
        raise ValueError("This pack does not store its experts one by one, so they cannot be streamed")
    first = [found[layers[0], 0, part] for part in range(len(PARTS))]
    if any(found[key][2:] != first[key[2]][2:] for key in found):
        raise ValueError("The experts of this pack differ in size, so they cannot be streamed")
    where = np.array(
        [[[found[layer, e, p][:2] for p in range(len(PARTS))] for e in range(experts)] for layer in layers],
        dtype=np.int64,
    )
    return ExpertTable(
        layers, experts, [row[2] for row in first], [row[3] for row in first],
        [str(shard) for shard in shards], where[..., 0].astype(np.int32), where[..., 1],
    )


def is_trunk_expert(key: str) -> bool:
    return _EXPERT.match(key) is not None


def share_slots(average: int) -> list[int]:
    """Slots for every layer, ``average`` in the mean.

    Some layers send most text to the same hundred experts, others spread it over
    all of them. Beyond a floor, every slot goes to the most used expert that has
    none yet. On recorded answers that saves a third of the reads with half the
    experts in memory, and more than half with three quarters of them.
    """

    use = -np.sort(-np.load(_USE_FILE).astype(np.float32), axis=1)
    floor = min(average, max(96, average // 2))
    rest = use[:, floor:]
    given = np.zeros(rest.size, bool)
    given[np.argsort(-rest, axis=None, kind="stable")[: len(use) * (average - floor)]] = True
    return (floor + given.reshape(rest.shape).sum(axis=1)).tolist()


class Ahead(NamedTuple):
    """A layer's routing, done before its attention so the reads can start."""

    ids: mx.array
    weights: mx.array
    worklist: Optional[tuple[mx.array, ...]]  # as the paired kernels take it; None: a wide pass
    asked: Optional[mx.array]
    order: Optional[mx.array]
    fused: bool  # the router made the worklist itself (the rotated output path keys on this)


class ExpertStream:
    """The streamed experts of one loaded model."""

    def __init__(self, table: ExpertTable, slots: Sequence[int], *, uncached: bool) -> None:
        native = _engine.native_module()
        self.table, self.slots = table, [int(count) for count in slots]
        # The reader stores an expert as ``moe_gpu_layout`` does at load, or in the
        # pack's own order when the kernels have no layout for its size.
        inner, outer = (int(v) for v in (table.part_shapes[2][0], table.part_shapes[0][0]))
        if outer % 1024 == 0 and inner % 256 == 0:
            layout = (inner, outer)
            shapes = [
                (outer, inner // 32, 4), (outer, inner // 32), (inner // 256, outer, 32), (inner // 256, outer // 32, 256),
            ]
        else:
            layout = (0, 0)
            shapes = [(rows, last // 4 if leaf == "weight" else last)
                      for (rows, last), (_proj, leaf) in zip(table.part_shapes, PARTS)]
        self.arrays = [
            mx.zeros((count, *shape), dtype=mx.uint32 if leaf == "weight" else mx.uint8)
            for count in self.slots for shape, (_proj, leaf) in zip(shapes, PARTS)
        ]
        mx.eval(self.arrays)
        self.bank = native.ExpertBank(
            len(table.sublayers), table.experts, table.part_bytes, table.files,
            table.file_of.ravel().tolist(), table.offset_of.ravel().tolist(),
            self.arrays, *layout, uncached, KEEP,
        )

    @property
    def slot_bytes(self) -> int:
        return sum(self.slots) * self.table.expert_bytes

    def fill(self) -> None:
        """Load the experts most text uses, so the first answer does not start cold."""

        use = np.load(_USE_FILE).astype(np.float32) / (1 - KEEP)
        for layer, row in enumerate(use):
            chosen = np.argsort(row, kind="stable")[-self.slots[layer] :]
            for start in range(0, len(chosen), GROUP):
                group = chosen[start : start + GROUP]
                self.bank.load(layer, group.tolist(), row[group].tolist(), [])

    def layer(self, sublayer: int) -> "LayerExperts":
        return LayerExperts(self, self.table.sublayers.index(sublayer))

    def report(self) -> dict[str, Any]:
        stats = dict(self.bank.stats())
        rounds = stats["turns"] / max(1, len(self.table.sublayers))
        per_round = lambda value: round(value / rounds, 3) if rounds else None
        return {
            "slots_per_layer": round(sum(self.slots) / len(self.slots)),
            "slots_fewest_most": [min(self.slots), max(self.slots)],
            "experts_per_layer": self.table.experts,
            "resident_gb": round(self.slot_bytes / 2**30, 2),
            "found_in_memory": round(1 - (stats["misses"] + stats["ordered_early_right"]) / stats["picks"], 4) if stats["picks"] else None,
            "read_when_asked_per_round": per_round(stats["misses"]),
            "read_ahead_per_round": per_round(stats["ordered_early"] - stats["ordered_early_dropped"]),
            "read_ahead_and_used_per_round": per_round(stats["ordered_early_right"]),
            "gpu_waited_ms_per_round": per_round(1000 * stats["gpu_waited_s"]),
            **{key: round(value, 3) if isinstance(value, float) else value for key, value in stats.items()},
        }


class LayerExperts:
    """One routed layer's view of the stream; ``NemoChonkLatentMoE`` calls it."""

    def __init__(self, stream: ExpertStream, index: int) -> None:
        self.stream, self.index, self.slots = stream, index, stream.slots[index]
        self.next: Optional["LayerExperts"] = None
        # The router of the next routed layer, asked early for a guess (set by the model).
        self.guess_next: Optional[Any] = None
        # The last pass's outputs: until the GPU has them, it reads this layer's slots.
        self.last: tuple[mx.array, ...] = ()
        self.w1, self.w1_scales, self.w2, self.w2_scales = stream.arrays[4 * index : 4 * index + 4]

    def begin(self, route: tuple, router_input: Optional[mx.array] = None) -> Ahead:
        """``router_input``: what ``route`` was made from. The next layer's router names
        most of its own experts from it, so their reads start a layer early."""

        if self.index == 0 and (why := self.stream.bank.error()):
            raise RuntimeError(why)
        ids, weights = route[0], route[1]
        rows, top_k = ids.shape
        fused = len(route) == 3
        if rows * top_k <= min(_MAX_PICKS, self.slots):
            worklist = route[2] if fused else _moe.moe_build_paired_worklist(ids)
            picks, after = ids.reshape(-1), self.last
            if router_input is None or self.next is None:
                guess = mx.full(picks.shape, -1, mx.int32)
            else:
                guess = self.guess_next(router_input)[0].reshape(-1)
                after += self.next.last  # the guess may overwrite that layer's slots
            asked = self.stream.bank.ask(self.index, worklist[0], picks, guess, *after)
            return Ahead(ids, weights, worklist, asked, None, fused)
        order = mx.argsort(ids.reshape(-1).astype(mx.uint32)).astype(mx.uint32)
        mx.async_eval(ids, order)
        return Ahead(ids, weights, None, None, order, fused)

    def finish(
        self, z: mx.array, ahead: Ahead, norm: mx.array, *, eps: float, clamp_scale: float,
        output_signs: Optional[mx.array], after: tuple[mx.array, ...],
    ) -> mx.array:
        """The routed experts' sum, normed: ``moe_mxfp4_latent_forward`` from slots."""

        settings = {"clamp_scale": clamp_scale, "round_clamped_io": True}
        if ahead.asked is not None:
            slots = self.stream.bank.take(self.index, ahead.asked, z, *after)
            out = self._paired(
                z, slots[1].reshape(ahead.ids.shape), ahead.weights, (slots[0], *ahead.worklist[1:]),
                norm, eps, output_signs, settings,
            )
            self.last = (out,)
            return out
        mx.async_eval(z, *after)
        mx.eval(self.last)
        self.last = ()
        if ahead.ids.shape[0] <= 32:
            return self._split_rows(z, ahead, norm, eps, output_signs, settings)
        picks = self._wide(z, ahead, settings)
        return _moe.moe_weighted_sum_rmsnorm(picks, ahead.weights, norm, eps=eps, output_signs=output_signs)

    def _paired(self, z, slots, weights, worklist, norm, eps, output_signs, settings) -> mx.array:
        """``slots``: of every pick. ``worklist``: with slots for its expert numbers."""

        return _moe.moe_mxfp4_latent_forward(
            z, self.w1, self.w1_scales, self.w2, self.w2_scales, slots, weights, norm,
            worklist=worklist, output_signs=output_signs, eps=eps, **settings,
        )

    def _split_rows(self, z, ahead, norm, eps, output_signs, settings) -> mx.array:
        """A short pass that could pick more experts than there are slots: fewer rows at a time."""

        rows, top_k = ahead.ids.shape
        step, out = self.slots // top_k, []
        for start in range(0, rows, step):
            ids = ahead.ids[start : start + step]
            eid, *rest = _moe.moe_build_paired_worklist(ids)
            wanted = np.array(eid)
            distinct = np.unique(wanted[wanted >= 0])
            if out:
                mx.eval(out[-1])
            slot_of = np.full(self.stream.table.experts + 1, -1, np.int32)
            slot_of[distinct] = self.stream.bank.load(self.index, distinct.tolist(), [1.0] * len(distinct), [])
            out.append(self._paired(
                z[start : start + step], mx.array(slot_of[np.array(ids)]), ahead.weights[start : start + step],
                (mx.array(slot_of[wanted]), *rest), norm, eps, output_signs, settings,
            ))
        mx.eval(out[-1])
        return mx.concatenate(out)

    def _wide(self, z: mx.array, ahead: Ahead, settings: dict) -> mx.array:
        """Every pick's output ``[rows, top_k, 768]``, one group of experts at a time.

        A group keeps each of its experts' whole pick list in the resident
        kernel's order, so every 32-row tile is the tile the resident model runs.
        """

        bank, rows, top_k = self.stream.bank, *ahead.ids.shape
        flat, order = np.array(ahead.ids).reshape(-1), np.array(ahead.order)
        experts, starts, counts = np.unique(flat[order], return_index=True, return_counts=True)
        # What decoding these rows three at a time would have left as scores.
        turns = rows // 2
        used = np.minimum(3.0 * counts / rows, 1.0) * (1 - KEEP**turns) / (1 - KEEP)
        bank.note(self.index, experts.tolist(), used.tolist(), turns)
        here = np.array(bank.resident(self.index))[experts] >= 0
        by_use = np.argsort(-counts, kind="stable")
        inside, missing = by_use[here[by_use]], by_use[~here[by_use]]
        size = min(GROUP, self.slots // 3)
        # The least used of those in memory go first: their slots take the first reads.
        keep = max(0, len(inside) - size)
        groups = [inside[keep:], inside[:keep]] if len(missing) else [inside]
        groups += [missing[i : i + size] for i in range(0, len(missing), size)]
        parts, picked, before = [], [], []
        for group in (g for g in groups if len(g)):
            if len(parts) >= 2:
                mx.eval(parts[-2])  # its slots may be overwritten now; the last group's may not
            names = experts[group].tolist()
            slots = np.array(bank.load(self.index, names, [], before), dtype=np.int64)
            before = names
            by_slot = np.argsort(slots)
            group, slots = group[by_slot], slots[by_slot]
            sizes = counts[group]
            picks = np.concatenate([order[starts[g] : starts[g] + counts[g]] for g in group])
            offsets = np.zeros(self.slots + 1, np.uint32)
            offsets[slots + 1] = sizes
            parts.append(self._group(
                z[mx.array((picks // top_k).astype(np.uint32))],
                mx.array(np.repeat(slots, sizes).astype(np.int32))[:, None],
                mx.array(np.cumsum(offsets, dtype=np.uint32)), settings,
            ))
            mx.async_eval(parts[-1])
            picked.append(picks)
        mx.eval(parts[-1])
        back = np.empty(rows * top_k, np.uint32)
        back[np.concatenate(picked)] = np.arange(rows * top_k, dtype=np.uint32)
        return mx.concatenate(parts)[mx.array(back)].reshape(rows, top_k, -1)

    def _group(self, z: mx.array, slots: mx.array, offsets: mx.array, settings: dict) -> mx.array:
        rows = slots.shape[0]
        csr = (mx.arange(rows, dtype=mx.uint32), offsets)
        tiles = _moe.moe_build_panel_tiles(offsets, self.slots, rows)
        same = {"force_panel": True, "csr": csr, "panel_tiles": tiles}
        hidden = _moe.moe_mxfp4_up_act(z, self.w1, self.w1_scales, slots, **settings, **same)
        return _moe.moe_mxfp4_down(hidden, self.w2, self.w2_scales, slots, **same)[:, 0]


def slots_for_this_mac(config: dict, shards: list[Path]) -> Optional[int]:
    """Experts per layer to keep in memory, on average; None when the whole pack fits.

    Raises ``ModelTooLargeError`` for a Mac too small to run the pack at all.
    """

    from .errors import ModelTooLargeError
    from .memory_plan import nano_placement

    placement = nano_placement(config, sum(shard.stat().st_size for shard in shards))
    if placement is None or placement.mode == "memory":
        return None
    if placement.mode == "refuse":
        raise ModelTooLargeError(placement.describe())
    return placement.slots


def open_stream(shards: list[Path], slots: int) -> ExpertStream:
    from .memory_plan import GIB, effective_planning_ram_bytes

    # A Mac this small has no room for a second copy of the experts in the page cache.
    uncached = (effective_planning_ram_bytes() or 0) <= 48 * GIB
    return ExpertStream(read_table(shards), share_slots(slots), uncached=uncached)
