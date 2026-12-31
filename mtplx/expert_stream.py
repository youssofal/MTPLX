# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run Mistral 5 Nano and Flash-Next on Macs that cannot hold all of their experts.

Their weights are nine tenths experts, 512 a layer, ten picked per token. A streamed
model keeps some of them in memory, more in layers that spread their picks widely,
and reads the rest from the pack's own files as they are picked. The expert kernels
are the resident model's, handed slot numbers for expert numbers, so the answer is
bit for bit the same.

Decode (up to 32 rows): the native service (``native/engine/expert_stream.mm``) answers
a layer's picks inside the round's one command buffer. No Python runs per round. Nano
routes before its attention, so its reads run behind it; Flash-Next routes after its
own (``mtplx.expert_stream_qwen4``).

Prompts touch nearly every expert, so a wide pass goes through a layer's experts
in groups. The reads start as soon as the picks are known and run behind the
layer's attention and the experts already in memory. Experts the text keeps using
move into the layer's slots, the others pass through a small stage.

A long prompt is read in steps, and each step would read its missing experts anew.
So several steps go through the model side by side (``shared_by_steps``): each layer does
its attention step by step, as the resident model does, and then its experts once
for all of them.
"""

from __future__ import annotations

import json
import re
import struct
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, NamedTuple, Optional, Sequence

import mlx.core as mx
import numpy as np

from .compile_state import in_compiled_step_body
from .engine import runtime as _engine
from .kernels import nemochonk_moe as _moe
from .rehearsal import spare

PARTS = (("w1", "weight"), ("w1", "weight_scale"), ("w2", "weight"), ("w2", "weight_scale"))
# A pack that stacks a layer's experts stores nine planes; the kernels read gate over up as one matrix.
PLANES = (
    ("gate_proj", "weight"), ("up_proj", "weight"), ("gate_proj", "scales"), ("up_proj", "scales"),
    ("gate_proj", "biases"), ("up_proj", "biases"), ("down_proj", "weight"), ("down_proj", "scales"), ("down_proj", "biases"),
)
# How much of an expert's use count survives a round. Best of six on recorded
# coding and prose answers at every slot count from 25% to 80%.
KEEP = 0.98
# Experts of one read of a wide prompt pass, how many such reads the stage holds, and
# the most picks the GPU gets at once (8 KB of scratch each).
GROUP = 32
STAGE = 4
_PICKS_AT_ONCE = 8192
# From so many rows on, a pass needs nearly every expert of every layer.
_NEARLY_ALL_ROWS = 2048
# Rows of one step of a long prompt. The whole model takes twice as many on tensor units,
# for the sake of its experts; here those are shared by the steps anyway.
STEP = 2048
# Working memory of such a pass: what does not grow with it, and each row's share.
_PASS_BYTES = 512 << 20
_PASS_ROW_BYTES = 128 << 10
_MAX_PICKS = 320  # one turn of the native service
_EXPERT = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")
_PLANE = re.compile(r"^language_model\.model\.layers\.(\d+)\.mlp\.switch_mlp\.(\w+)\.(weight|scales|biases)$")
# How often one round of ordinary text uses each expert, [layer, expert]. All tiers
# carry the same experts, so one table serves them.
_USE_FILE = Path(__file__).parent / "data" / "nano_expert_use.npy"
_USE_FILE_STACKED = Path(__file__).parent / "data" / "flash_next_expert_use.npy"


class ExpertTable(NamedTuple):
    """Where every trunk expert lies in a pack's files."""

    sublayers: list[int]
    experts: int
    part_bytes: list[int]
    part_shapes: list[tuple[int, ...]]
    files: list[str]
    file_of: np.ndarray  # [layer, expert, part]
    offset_of: np.ndarray
    slot_shapes: list[tuple[tuple[int, ...], Any]]  # one expert's share of each array a layer keeps, and its type
    array_of: list[int]  # the array each part goes to
    layout: tuple[int, int] = (0, 0)  # outputs and channels when a slot holds Nano's kernel layout
    use_file: Path = _USE_FILE

    @property
    def expert_bytes(self) -> int:
        return sum(self.part_bytes)


def _headers(shards: list[Path]) -> Iterator[tuple[int, int, dict[str, Any]]]:
    """Every shard's number, where its weights begin, and its safetensors header; no weight is touched."""

    for number, shard in enumerate(shards):
        with open(shard, "rb") as handle:
            length = struct.unpack("<Q", handle.read(8))[0]
            yield number, 8 + length, json.loads(handle.read(length))


def read_table(shards: list[Path]) -> ExpertTable:
    """The table of a pack that stores its experts one by one, or stacks each layer's."""

    found: dict[tuple[int, int, int], tuple[int, int, int, tuple[int, ...]]] = {}
    planes: dict[tuple[int, int], tuple[int, int, int, tuple[int, ...], str]] = {}
    for number, start, header in _headers(shards):
        for key, row in header.items():
            match = _EXPERT.match(key)
            plane = None if match else _PLANE.match(key)
            if plane:
                begin, end = row["data_offsets"]
                planes[int(plane[1]), PLANES.index((plane[2], plane[3]))] = (
                    number, start + begin, end - begin, tuple(row["shape"]), row["dtype"]
                )
            if match:
                part = PARTS.index((match[3], match[4]))
                begin, end = row["data_offsets"]
                found[int(match[1]), int(match[2]), part] = (
                    number, start + begin, end - begin, tuple(row["shape"])
                )
    if planes:
        return _stacked_table(shards, planes)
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
    # The reader stores an expert as ``moe_gpu_layout`` does at load, or in the
    # pack's own order when the kernels have no layout for its size.
    inner, outer = (int(v) for v in (first[2][3][0], first[0][3][0]))
    if outer % 1024 == 0 and inner % 256 == 0:
        layout = (inner, outer)
        shapes = [
            (outer, inner // 32, 4), (outer, inner // 32), (inner // 256, outer, 32), (inner // 256, outer // 32, 256),
        ]
    else:
        layout = (0, 0)
        shapes = [(rows, last // 4 if leaf == "weight" else last)
                  for (rows, last), (_proj, leaf) in zip((row[3] for row in first), PARTS)]
    return ExpertTable(
        layers, experts, [row[2] for row in first], [row[3] for row in first],
        [str(shard) for shard in shards], where[..., 0].astype(np.int32), where[..., 1],
        [(shape, mx.uint32 if leaf == "weight" else mx.uint8) for shape, (_proj, leaf) in zip(shapes, PARTS)],
        list(range(len(PARTS))), layout,
    )


def _stacked_table(shards: list[Path], planes: dict[tuple[int, int], tuple]) -> ExpertTable:
    """Of a pack with one ``[experts, rows, columns]`` tensor a plane and layer."""

    layers = sorted({layer for layer, _plane in planes})
    first = [planes.get((layers[0], plane)) for plane in range(len(PLANES))]
    if len(planes) != len(layers) * len(PLANES) or None in first:
        raise ValueError("This pack does not hold gate, up and down experts in quantized planes, so they cannot be streamed")
    if any(planes[key][2:] != first[key[1]][2:] for key in planes):
        raise ValueError("The experts of this pack differ in size, so they cannot be streamed")
    experts = first[0][3][0]
    part_bytes = [size // experts for _file, _at, size, _shape, _dtype in first]
    ranks = np.arange(experts, dtype=np.int64)[:, None]
    file_of = np.array([[planes[layer, p][0] for p in range(len(PLANES))] for layer in layers], np.int32)
    offset_of = np.array([[planes[layer, p][1] for p in range(len(PLANES))] for layer in layers], np.int64)
    dtypes = {"U32": mx.uint32, "BF16": mx.bfloat16, "F16": mx.float16}
    gate, down = first[0::2][:3], first[6:]
    return ExpertTable(
        layers, experts, part_bytes, [row[3][1:] for row in first], [str(shard) for shard in shards],
        np.repeat(file_of[:, None], experts, 1), offset_of[:, None] + ranks * np.array(part_bytes, np.int64),
        [((2 * shape[1], shape[2]), dtypes[dtype]) for _f, _a, _s, shape, dtype in gate]
        + [(shape[1:], dtypes[dtype]) for _f, _a, _s, shape, dtype in down],
        [0, 0, 1, 1, 2, 2, 3, 4, 5], use_file=_USE_FILE_STACKED,
    )


def is_trunk_expert(key: str) -> bool:
    return _EXPERT.match(key) is not None or _PLANE.match(key) is not None


def share_slots(average: int, use_file: Path = _USE_FILE) -> list[int]:
    """Slots for every layer, ``average`` in the mean.

    Some layers send most text to the same hundred experts, others spread it over
    all of them. Beyond a floor, every slot goes to the most used expert that has
    none yet. On recorded answers that saves a third of the reads with half the
    experts in memory, and more than half with three quarters of them.
    """

    use = -np.sort(-np.load(use_file).astype(np.float32), axis=1)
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


class _Read(NamedTuple):
    """Experts of a wide pass that come from the SSD together."""

    names: np.ndarray
    places: np.ndarray
    arrays: tuple  # the layer's own or the stage
    after: Optional[int]  # the read whose output frees the places, 0: the experts that leave
    begun: bool = False  # by the layer before, which guessed them


def _cut(names: np.ndarray, counts: np.ndarray, pieces: int) -> deque[np.ndarray]:
    """Split experts into pieces of about as many picks."""

    total = np.cumsum(counts[names])
    ends = np.searchsorted(total, np.arange(1, pieces) * (total[-1] if len(total) else 0) / pieces)
    return deque(piece for piece in np.split(names, ends) if len(piece))


class ExpertStream:
    """The streamed experts of one loaded model."""

    # Reads a wide pass begins for the next layer behind its own. Only for a model that routes after
    # its attention, during which the SSD would stand still.
    reads_ahead = 0
    # Whether the service stays awake between a round's layers: nothing hides the answers of such a model.
    awake = False
    # How many of a row's picks are read early when a layer is only guessed, best first.
    named = 6
    # The most words a round checks at once when the answer copies a passage.
    copied_words = 24

    def __init__(self, table: ExpertTable, slots: Sequence[int], *, uncached: bool, row_picks: int = 10) -> None:
        native = _engine.native_module()
        self.table, self.slots = table, [int(count) for count in slots]
        self.arrays = [
            mx.zeros((count, *shape), dtype=dtype)
            for count in (*self.slots, GROUP * (STAGE + self.reads_ahead)) for shape, dtype in table.slot_shapes
        ]
        self.stage = tuple(self.arrays[-len(table.slot_shapes) :])
        # What a layer that names no experts ahead says. One array for all, so a recorded round
        # meets it as an input and not as a constant of its own.
        self.nobody = mx.full((_MAX_PICKS,), -1, mx.int32)
        # Outputs of the last layer that went through the stage: until the GPU has them, it reads there.
        self.on_stage: tuple[mx.array, ...] = ()
        # What the layers of the last pass gave out. Not a compiled round's: MLX traces that once
        # and runs it often, and the round after it cannot start before the host has read it.
        self.running: list[mx.array] = []
        # A layer and its experts that are being read onto the stage's last places before it picked any.
        self.coming: Optional[tuple["LayerExperts", np.ndarray]] = None
        self.rehearsing = False
        spare(self)
        mx.eval(self.arrays, self.nobody)
        self.bank = native.ExpertBank(
            len(table.sublayers), table.experts, table.part_bytes, table.array_of, table.files,
            table.file_of.ravel().tolist(), table.offset_of.ravel().tolist(),
            self.arrays, *table.layout, uncached, KEEP, row_picks, min(self.named, row_picks), self.awake,
        )

    @property
    def slot_bytes(self) -> int:
        return sum(self.slots) * self.table.expert_bytes

    def fill(self) -> None:
        """Load the experts most text uses, so the first answer does not start cold."""

        use = np.load(self.table.use_file).astype(np.float32) / (1 - KEEP)
        for layer, row in enumerate(use):
            # In their own order: in a layer with room for all, expert e then lies in slot e.
            chosen = np.sort(np.argsort(row, kind="stable")[-self.slots[layer] :])
            for start in range(0, len(chosen), GROUP):
                group = chosen[start : start + GROUP]
                self.bank.load(layer, group.tolist(), row[group].tolist(), [])

    def rehearse(self, on: bool) -> None:
        """A rehearsal proves programs on invented text. While one runs, any expert in memory will
        do: reading that text's own would push out the ones people need, and take seconds."""

        self.rehearsing = on
        self.bank.rehearse(on)

    def settle(self) -> None:
        """Before a pass: the GPU is through with the last one's slots and mail."""

        if why := self.bank.error():
            raise RuntimeError(why)
        running, self.running = self.running, []
        mx.eval(running)
        if self.coming is not None:  # the last prompt was given up between two layers
            self.bank.await_(self.coming[0].index, self.coming[1].tolist())
            self.coming = None

    def prompt_rows(self) -> int:
        """How much of a long prompt the model is given at once, memory permitting; 0: the usual chunk.

        A pass reads every missing expert once, so a wider one reads less. That only
        helps while the SSD takes longer than the GPU: with tensor units and few
        experts in memory. A pass cannot be stopped half way, so it is no wider than
        that takes.
        """

        from . import nax_detect

        few = sum(self.slots) < 200 * len(self.slots)
        return 4 * STEP if few and nax_detect.nax_available() else 0

    @staticmethod
    def steps(rows: int) -> list[slice]:
        """The steps ``rows`` of a prompt are read in; a short rest joins the last, as everywhere."""

        starts = list(range(0, max(1, rows - STEP // 4), STEP))
        return [slice(start, end) for start, end in zip(starts, (*starts[1:], rows))]

    @staticmethod
    def prompt_working_bytes(rows: int, **_plan: Any) -> int:
        """Memory ``rows`` of a prompt need beyond weights and conversation."""

        return _PASS_BYTES + rows * _PASS_ROW_BYTES

    share = staticmethod(share_slots)

    def layer(self, sublayer: int) -> "LayerExperts":
        return LayerExperts(self, self.table.sublayers.index(sublayer))

    def own(self, index: int) -> tuple[mx.array, ...]:
        """The slot arrays of the ``index``-th routed layer."""

        kinds = len(self.table.slot_shapes)
        return tuple(self.arrays[kinds * index : kinds * (index + 1)])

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
        # How the next routed layer would route from a given state (set by the model).
        self.guess_next: Optional[Any] = None
        self.is_last = index + 1 == len(stream.slots)
        # The next layer that lacks experts, where a wide pass reads them ahead (``reads_ahead``).
        self.follower: Optional["LayerExperts"] = None
        # Steps of a prompt that wait to go through the experts together; None: each on its own.
        self.waiting: Optional[list[tuple]] = None
        self.own = stream.own(index)

    def begin(self, route: tuple, streams: Optional[mx.array] = None) -> Ahead:
        """``streams``: the state in front of this layer. The next routed layer names most
        of its own experts from it, so their reads start a layer early."""

        if self.index == 0 and not in_compiled_step_body():
            self.stream.settle()
        ids, weights = route[0], route[1]
        rows, top_k = ids.shape
        fused = len(route) == 3
        if self.waiting is not None:
            return Ahead(ids, weights, None, None, None, fused)
        if rows * top_k <= min(_MAX_PICKS, self.slots):
            worklist = route[2] if fused else _moe.moe_build_paired_worklist(ids)
            picks = ids.reshape(-1)
            if streams is None or self.next is None:
                guess = self.stream.nobody[: picks.shape[0]]
            else:
                guess = self.guess_next(streams)[0].reshape(-1)
            asked = self.stream.bank.ask(self.index, worklist[0], picks, guess)
            return Ahead(ids, weights, worklist, asked, None, fused)
        ids, order = self._sorted(ids)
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
            if not in_compiled_step_body():
                self.stream.running.append(out)
                if self.is_last:  # its mail is read before a compiled round overwrites it
                    mx.async_eval(self.stream.running)
            return out
        if self.waiting is not None:
            later = _engine.native_module().ExpertLater()
            self.waiting.append((z, ahead, after, later, norm, eps, output_signs, settings))
            return later.array(z)
        if ahead.ids.shape[0] <= 32:
            mx.async_eval(z, *after)
            return self._split_rows(z, ahead, norm, eps, output_signs, settings)
        picks = self._in_rows([(z, *after)], ahead.ids, ahead.order, settings)
        return _moe.moe_weighted_sum_rmsnorm(picks, ahead.weights, norm, eps=eps, output_signs=output_signs)

    @contextmanager
    def shared_by_steps(self) -> Iterator[None]:
        """The steps of a prompt that pass this layer inside it go through the experts at its end, as one."""

        self.waiting = []
        try:
            yield
            steps = self.waiting
        finally:
            self.waiting = None
        if steps:
            self._together(steps)

    def _together(self, steps: list[tuple]) -> None:
        """Take steps through the experts, and give each its part of the result."""

        ids, order = self._sorted(mx.concatenate([step[1].ids for step in steps]))
        fronts = [(step[0], *step[2]) for step in steps]
        picks, start = self._in_rows(fronts, ids, order, steps[0][-1]), 0
        for z, ahead, _after, later, norm, eps, output_signs, _settings in steps:
            end = start + z.shape[0]
            later.set(out := _moe.moe_weighted_sum_rmsnorm(
                picks[start:end], ahead.weights, norm, eps=eps, output_signs=output_signs))
            mx.async_eval(out)
            start = end

    def _sorted(self, ids: mx.array) -> tuple[mx.array, mx.array]:
        """A wide pass's picks and their order by expert: the reads need no more than this."""

        if self.stream.rehearsing:  # as the native service answers then: whatever lies in slot `expert % slots`
            slot_of, picked = np.array(self.stream.bank.resident(self.index)), np.array(ids)
            here = np.flatnonzero(slot_of >= 0)
            lies_in = here[np.argsort(slot_of[here])]
            ids = mx.array(np.where(slot_of[picked] >= 0, picked, lies_in[picked % len(here)]), dtype=ids.dtype)
        order = mx.argsort(ids.reshape(-1).astype(mx.uint32)).astype(mx.uint32)
        mx.async_eval(ids, order)
        return ids, order

    def _paired(self, z, slots, weights, worklist, norm, eps, output_signs, settings) -> mx.array:
        """``slots``: of every pick. ``worklist``: with slots for its expert numbers."""

        return _moe.moe_mxfp4_latent_forward(
            z, *self.own, slots, weights, norm,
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
            used = [] if self.stream.rehearsing else [1.0] * len(distinct)
            slot_of[distinct] = self.stream.bank.load(self.index, distinct.tolist(), used, [])
            out.append(self._paired(
                z[start : start + step], mx.array(slot_of[np.array(ids)]), ahead.weights[start : start + step],
                (mx.array(slot_of[wanted]), *rest), norm, eps, output_signs, settings,
            ))
        mx.eval(out[-1])
        return mx.concatenate(out)

    def _in_rows(self, fronts: list[tuple[mx.array, ...]], ids: mx.array, order: mx.array, settings: dict) -> mx.array:
        """Every pick's output, ``[rows, top_k, 768]``."""

        out, back = self._wide(fronts, ids, order, settings)
        return out[back].reshape(*ids.shape, -1)

    def _wide(
        self, fronts: list[tuple[mx.array, ...]], ids: mx.array, order: mx.array, settings: Any
    ) -> tuple[mx.array, mx.array]:
        """Every pick's output, one group of experts at a time, and where each pick's lies.

        ``fronts``: what each step computes ahead of its experts, their input first.
        A group keeps each of its experts' whole pick list in the resident
        kernel's order, so every tile is the tile the resident model runs.
        """

        stream, bank, rows, top_k = self.stream, self.stream.bank, *ids.shape
        mx.async_eval(*fronts[0])
        mx.eval(stream.on_stage)
        order = np.array(order)
        by_expert = np.array(ids).reshape(-1)[order]
        counts = np.bincount(by_expert, minlength=stream.table.experts)
        first = np.cumsum(counts) - counts
        turns = rows // 2
        # The scores decoding these rows three at a time would have left: half the
        # step's average, half its recent rows. Halves the reads of the first rounds.
        average = np.minimum(3 * counts / rows, 1) * (1 - KEEP**turns) / (1 - KEEP)
        recent = np.bincount(by_expert, 0.67 * KEEP ** ((rows - 1 - order // top_k) / 2), len(counts))
        experts = np.flatnonzero(counts)
        used = (experts.tolist(), ((average + recent) / 2)[experts].tolist(), turns)
        score = np.array(bank.note(self.index, *(([], [], 0) if stream.rehearsing else used)))
        slot_of = np.array(bank.resident(self.index))
        owner, coming = stream.coming or (None, None)
        early = coming if owner is self else np.empty(0, np.int64)
        stream.coming = None

        here, picked, stay = slot_of >= 0, counts > 0, np.zeros(len(counts), bool)
        absent = ~here
        absent[early] = False  # they lie on the stage and leave after this pass
        best = np.argsort(np.where(here | (picked & absent), -score, np.inf), kind="stable")
        stay[best[: self.slots]] = True
        new, visiting = (best[(picked & absent & which)[best]] for which in (stay, ~stay))
        leaving, staying = (np.flatnonzero(picked & here & which) for which in (~stay, stay))
        # A slot is free now, or once the GPU has run the experts that leave.
        free = np.setdiff1d(np.arange(self.slots), slot_of[here & (stay | picked)])
        reads: deque[_Read] = deque()
        for i in range(0, len(early), GROUP):
            names, places = early[i : i + GROUP], GROUP * STAGE + np.arange(i, min(i + GROUP, len(early)))
            if picked[names].any():
                reads.append(_Read(names[picked[names]], places[picked[names]], stream.stage, None, True))
        begun = len(reads)
        for i in range(0, min(len(new), len(free)), GROUP):
            names = new[: len(free)][i : i + GROUP]
            reads.append(_Read(names, free[i : i + len(names)], self.own, None))
        before = len(reads) + 1
        for i in range(0, len(visiting), GROUP):
            names, turn = visiting[i : i + GROUP], i // GROUP
            places = np.arange(len(names)) + turn % STAGE * GROUP
            reads.append(_Read(names, places, stream.stage, before + turn - STAGE if turn >= STAGE else None))
        for i in range(len(free), len(new), GROUP):
            names = new[i : i + GROUP]
            reads.append(_Read(names, slot_of[leaving][i - len(free) :][: len(names)], self.own, 0))

        parts: list[mx.array] = []
        ran: list[np.ndarray] = []
        outputs: list[Optional[mx.array]] = []  # of the experts that leave, then of every read
        ordered: deque[_Read] = deque()

        def start_reads(wait: bool = False) -> None:
            while reads:
                after = reads[0].after
                if after is not None and (after >= len(outputs) or not bank.done(outputs[after])):
                    if ordered or not wait:
                        return
                    mx.eval(outputs[after])
                read = reads.popleft()
                if not read.begun:
                    bank.fetch(self.index, read.names.tolist(), read.places.tolist(), read.arrays is stream.stage)
                ordered.append(read)

        def run(names: np.ndarray, places: np.ndarray, arrays: tuple) -> mx.array:
            if len(parts) >= 3:
                mx.eval(parts[-3])  # bounds the scratch
            names, places = names[np.argsort(places)], np.sort(places)
            picks = np.concatenate([order[first[e] : first[e] + counts[e]] for e in names])
            offsets = np.zeros(arrays[0].shape[0] + 1, np.uint32)
            offsets[places + 1] = counts[names]
            parts.append(self._group(z, picks, top_k, np.cumsum(offsets, dtype=np.uint32), arrays, settings))
            mx.async_eval(parts[-1])
            ran.append(picks)
            return parts[-1]

        # The experts in memory keep the GPU busy between the ones that are read.
        pieces = _cut(staying, counts, max(len(reads) + 1, int(counts[staying].sum()) // _PICKS_AT_ONCE + 1))
        start_reads()
        for front, following in zip(fronts, fronts[1:]):
            mx.async_eval(*following)
            mx.eval(front)  # no more than two steps' working memory
        z = mx.concatenate([front[0] for front in fronts])
        outputs.append(run(leaving, slot_of[leaving], self.own) if len(leaving) else None)
        handed_on = False
        while pieces or reads or ordered or not handed_on:
            if pieces:
                names = pieces.popleft()
                run(names, slot_of[names], self.own)
            start_reads(wait=True)
            if not handed_on and not reads and len(outputs) > begun:
                # All of this layer's reads are ordered: the SSD goes on to the next one's, and so do the
                # stage's last places, once what lay there has arrived, picked or not, and has been used.
                if begun:
                    mx.eval(outputs[begun])
                bank.await_(self.index, early.tolist())
                if self.follower is not None and rows >= _NEARLY_ALL_ROWS and not stream.rehearsing:
                    stream.coming = (self.follower, self.follower.read_ahead())
                handed_on = True
            if ordered:
                read = ordered.popleft()
                bank.await_(self.index, read.names.tolist())
                outputs.append(run(read.names, read.places, read.arrays))
        stream.on_stage = tuple(parts)
        if self.is_last:  # nothing else makes a compiled round wait for these slots
            mx.eval(stream.on_stage)
            stream.on_stage = ()
        back = np.empty(rows * top_k, np.uint32)
        back[np.concatenate(ran)] = np.arange(rows * top_k, dtype=np.uint32)
        return mx.concatenate(parts), mx.array(back)

    def read_ahead(self) -> np.ndarray:
        """Begin to read experts this layer lacks and will most likely need, before it has picked."""

        bank = self.stream.bank
        lacking = np.flatnonzero(np.array(bank.resident(self.index)) < 0)
        score = np.array(bank.note(self.index, [], [], 0))
        # Its most used ones may move into its slots after this pass: those it orders itself.
        likely = lacking[np.argsort(-score[lacking], kind="stable")][GROUP : GROUP * (1 + self.stream.reads_ahead)]
        bank.fetch(self.index, likely.tolist(), list(range(GROUP * STAGE, GROUP * STAGE + len(likely))), True)
        return likely

    def _group(self, z, picks: np.ndarray, top_k: int, offsets: np.ndarray, arrays: tuple, settings: dict) -> mx.array:
        """Outputs of ``picks``, sorted by their expert's place in ``arrays``; pick ``p`` is of row ``p // top_k``."""

        if _moe.short_prompt(z.shape[0]):  # as the model that holds all of its experts reads it
            places = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
            return _moe.moe_answer_experts(z, *arrays, picks // top_k, places, **settings)
        count = len(picks)
        plan = _moe.PromptPlan(
            mx.array(np.pad(picks // top_k, (0, 16)).astype(np.uint32)), mx.arange(count, dtype=mx.uint32),
            _moe.moe_prompt_tiles(mx.array(offsets), arrays[0].shape[0], count),
        )
        return _moe.moe_prompt_experts(z, *arrays, plan, **settings)


def slots_for_this_mac(config: dict, shards: list[Path]) -> Optional[int]:
    """Experts per layer to keep in memory, on average; None when the whole pack fits.

    Raises ``ModelTooLargeError`` for a Mac too small to run the pack at all.
    """

    from .errors import ModelTooLargeError
    from .memory_plan import expert_placement

    placement = expert_placement(config, sum(shard.stat().st_size for shard in shards))
    if placement is None or placement.mode == "memory":
        return None
    if placement.mode == "refuse":
        raise ModelTooLargeError(placement.describe())
    return placement.slots


def open_stream(
    shards: list[Path], slots: int, row_picks: int, *, kind: type[ExpertStream] = ExpertStream, uncached: bool = False
) -> ExpertStream:
    """``uncached``: read around the page cache, whatever the Mac's size."""

    from .memory_plan import GIB, effective_planning_ram_bytes

    # A Mac this small has no room for a second copy of the experts in the page cache.
    uncached = uncached or (effective_planning_ram_bytes() or 0) <= 48 * GIB
    table = read_table(shards)
    return kind(table, kind.share(slots, table.use_file), uncached=uncached, row_picks=row_picks)
