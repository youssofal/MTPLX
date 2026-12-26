# Portions of this file are adapted from MLX.
# Copyright (c) 2024 Apple Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Fixed Metal entrypoints for exact A3B whole-MoE small-row stages."""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from mtplx.metal_files import metal_beside
from .moe_persistent_m27 import stream_load_metal_header, stream_weight_hint_enabled
from ..runtime_options import env_bool

_METAL = metal_beside(__file__)


FOLD_STAGE1_ENV = "MTPLX_A3B_FOLD_STAGE1_FINALIZER"


HIDDEN = 2048
EXPERTS = 256
TOP_K = 8
INTERMEDIATE = 512
ACTIVATION_SLOTS = 9
STAGE1_THREADS = 256
STAGE1_PROJECTION_THREADGROUPS = EXPERTS // (8 * 4)
TILED_THREADS = 128
STAGE2_THREADGROUPS = ACTIVATION_SLOTS * (INTERMEDIATE // 16)
STAGE3_THREADGROUPS = HIDDEN // 16

_KERNELS: dict[str, Any] = {}


def _source_preamble(*, rows: int) -> str:
    return f"""
        using namespace metal;

        constexpr uint HIDDEN = {HIDDEN};
        constexpr uint EXPERTS = {EXPERTS};
        constexpr uint TOP_K = {TOP_K};
        constexpr uint INTERMEDIATE = {INTERMEDIATE};
        constexpr uint ACTIVATION_SLOTS = {ACTIVATION_SLOTS};
        constexpr uint ROWS = {rows};
    """


def _fixed_source(*, stage: int, rows: int, variant: str) -> str:
    common = _source_preamble(rows=rows)
    if stage == 1:
        return common + _stage1_source(
            target=variant.startswith("target"),
            rows=rows,
        )
    if stage == 2:
        return common + _stage2_source(
            target=variant.startswith("target"),
            rows=rows,
        )
    return common + _stage3_source(
        target=variant.startswith("target"),
        rows=rows,
    )


def _stage1_source(*, target: bool, rows: int) -> str:
    if target and rows in (2, 3):
        # Verify routes (2-row K1, 3-row k=2) share the split projection +
        # finalizer path; both sources loop over ROWS internally.
        return _target_m2_stage1_projection_source()
    projection = _target_stage1_projection() if target else _mtp_stage1_projection()
    prologue = _METAL["_stage1_source.prologue"]
    finalize = _METAL["_stage1_source.finalize"]
    return prologue + projection + finalize


def _target_m2_stage1_projection_source() -> str:
    return _METAL["_target_m2_stage1_projection_source"]


def _target_m2_stage1_finalizer_source() -> str:
    return _METAL["_target_m2_stage1_finalizer_source"]


def _target_stage1_projection() -> str:
    return _METAL["_target_stage1_projection"]


def _mtp_stage1_projection() -> str:
    return _METAL["_mtp_stage1_projection"]


def _stage2_source(*, target: bool, rows: int) -> str:
    if target:
        if rows in (2, 3):
            # Reuse fixed shared-expert gate+up weights once across all ROWS (2 or 3).
            return _target_m2_stage2_source()
        return _target_stage2_source()
    return _mtp_stage2_source()


def _target_stage2_source() -> str:
    return _METAL["_target_stage2_source"]


def _target_m2_stage2_source() -> str:
    return _METAL["_target_m2_stage2_source"]


def _mtp_stage2_source() -> str:
    return _METAL["_mtp_stage2_source"]


def _stage3_source(*, target: bool, rows: int) -> str:
    if target:
        if rows == 2:
            return _target_m2_stage3_source()
        if rows == 3:
            return _target_m3_stage3_source()
        return _target_stage3_source()
    return _mtp_stage3_source()


def _target_m2_routed_row_source(row: int) -> str:
    accumulator = f"routed_accumulator{row}"
    return f"""
        for (uint slot = 0; slot < TOP_K; ++slot) {{
            uint expert = expert_ids[{row} * TOP_K + slot];
            const device uchar* down_bytes =
                reinterpret_cast<const device uchar*>(
                    routed_down_weight
                    + expert * HIDDEN * (INTERMEDIATE / 8));
            const device bfloat* down_scale_values = routed_down_scales
                + expert * HIDDEN * (INTERMEDIATE / ROUTED_GROUP);
            const device bfloat* down_bias_values = routed_down_biases
                + expert * HIDDEN * (INTERMEDIATE / ROUTED_GROUP);
            uint k_lane = lane * VALUES_PER_LANE;
            float input_values[VALUES_PER_LANE];
            float input_sum = 0.0f;
            for (uint item = 0; item < VALUES_PER_LANE; item += 4) {{
                uint activation_base =
                    ({row} * ACTIVATION_SLOTS + slot) * INTERMEDIATE
                    + k_lane + item;
                float x0 = float(activations[activation_base]);
                float x1 = float(activations[activation_base + 1]);
                float x2 = float(activations[activation_base + 2]);
                float x3 = float(activations[activation_base + 3]);
                input_sum += x0 + x1 + x2 + x3;
                input_values[item] = x0;
                input_values[item + 1] = x1 / 16.0f;
                input_values[item + 2] = x2 / 256.0f;
                input_values[item + 3] = x3 / 4096.0f;
            }}
            float down_result[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
            for (uint result_index = 0; result_index < 4; ++result_index) {{
                uint output_column = output_base + result_index;
                uint weight_offset =
                    output_column * (INTERMEDIATE / 2) + k_lane / 2;
                const device ushort* down_packed =
                    reinterpret_cast<const device ushort*>(
                        down_bytes + weight_offset);
                float quantized_dot = 0.0f;
                // qdot4_affine routed row {row}
                for (uint piece = 0; piece < VALUES_PER_LANE / 4; ++piece) {{
                    ushort packed = down_packed[piece];
                    uint item = piece * 4;
                    quantized_dot +=
                        input_values[item] * float(packed & 0x000f)
                        + input_values[item + 1] * float(packed & 0x00f0)
                        + input_values[item + 2] * float(packed & 0x0f00)
                        + input_values[item + 3] * float(packed & 0xf000);
                }}
                uint metadata_index =
                    output_column * (INTERMEDIATE / ROUTED_GROUP)
                    + k_lane / ROUTED_GROUP;
                down_result[result_index] =
                    float(down_scale_values[metadata_index]) * quantized_dot
                    + input_sum * float(down_bias_values[metadata_index]);
            }}
            for (uint result_index = 0; result_index < 4; ++result_index) {{
                float down_sum = simd_sum(down_result[result_index]);
                if (lane == 0) {{
                    bfloat down_value = bfloat(down_sum);
                    bfloat route_product = bfloat(
                        float(down_value)
                        * float(route_scores[{row} * TOP_K + slot]));
                    {accumulator}[result_index] = bfloat(
                        float({accumulator}[result_index])
                        + float(route_product));
                }}
            }}
        }}
    """


def _target_m2_stage3_source() -> str:
    """Pair exact M2 rows so shared-down storage is consumed once per tile."""

    return (
        _METAL["_target_m2_stage3_source"]
        + _target_m2_routed_row_source(0)
        + _target_m2_routed_row_source(1)
        + _METAL["_target_m2_stage3_source.2"]
    )


def _target_m3_stage3_source() -> str:
    """Row-tripled M2 stage3 for the k=2 verify ``[primary, d1, d2]``.

    Byte-parity extension of the row-paired 2-row kernel: rows 0 and 1 are
    textually identical to ``_target_m2_stage3_source`` (routed rows reuse
    ``_target_m2_routed_row_source``; the shared per-row arithmetic is
    replicated verbatim), so a 3-row verify's first two rows bit-match the
    shipped M2 kernel, and every row bit-matches the single-row M1 route --
    the AR-exactness contract (install parity lane, limit 0.0).  Row 2 adds a
    third routed accumulator and a third shared partial that consumes the
    same single shared-down packed load already read for rows 0 and 1, so the
    weight read is amortized across all three verify rows.
    """

    return (
        _METAL["_target_m3_stage3_source"]
        + _target_m2_routed_row_source(0)
        + _target_m2_routed_row_source(1)
        + _target_m2_routed_row_source(2)
        + _METAL["_target_m3_stage3_source.2"]
    )


def _target_m2r1_stage3_source() -> str:
    """Row-0 of the paired M2 stage3: verbatim per-row arithmetic at ROWS=1.

    Every row-0 expression is textually identical to the M2 source (the
    routed part literally reuses `_target_m2_routed_row_source(0)`), so the
    compiled per-row arithmetic chain bit-matches the M2 kernel's row 0 --
    the M1 decode route must be indistinguishable per row from the M2
    verify route for the AR-exactness gate.  Row-1 lines are dropped.
    """

    return (
        _METAL["_target_m2r1_stage3_source"]
        + _target_m2_routed_row_source(0)
        + _METAL["_target_m2r1_stage3_source.2"]
    )


def _target_stage3_source() -> str:
    return _METAL["_target_stage3_source"]


def _mtp_stage3_source() -> str:
    return _METAL["_mtp_stage3_source"]


def all_whole_moe_sources() -> dict[str, str]:
    """Return all fixed sources for construction tests and self-checks."""

    return {
        "target_m1_stage1": _fixed_source(stage=1, rows=1, variant="target_q8g64"),
        "target_m2_stage1_projection": _fixed_source(
            stage=1, rows=2, variant="target_q8g64"
        ),
        "target_m2_stage1_finalizer": _source_preamble(rows=2)
        + _target_m2_stage1_finalizer_source(),
        "mtp_m1_stage1": _fixed_source(stage=1, rows=1, variant="mtp_dense"),
        "target_m1_stage2": _fixed_source(stage=2, rows=1, variant="target_q4g64"),
        "target_m2_stage2": _fixed_source(stage=2, rows=2, variant="target_q4g64"),
        "mtp_m1_stage2": _fixed_source(stage=2, rows=1, variant="mtp_q4g32_dense"),
        "target_m1_stage3": _fixed_source(stage=3, rows=1, variant="target_q4g64"),
        "target_m2_stage3": _fixed_source(stage=3, rows=2, variant="target_q4g64"),
        "mtp_m1_stage3": _fixed_source(stage=3, rows=1, variant="mtp_q4g32_dense"),
        # M2-arithmetic at ROWS=1: the single-row decode route whose per-row
        # chains bit-match the M2 verify kernels (AR-exactness contract).
        "target_m2r1_stage2": _source_preamble(rows=1) + _target_m2_stage2_source(),
        "target_m2r1_stage3": _source_preamble(rows=1) + _target_m2r1_stage3_source(),
        # M3 (k=2) verify route: same split stage1 + row-generic stage2 as M2,
        # recompiled at ROWS=3, and the row-tripled paired stage3.  Rows 0/1
        # bit-match the M2 kernels; every row bit-matches the M1 route.
        "target_m3_stage1_projection": _fixed_source(
            stage=1, rows=3, variant="target_q8g64"
        ),
        "target_m3_stage1_finalizer": _source_preamble(rows=3)
        + _target_m2_stage1_finalizer_source(),
        "target_m3_stage2": _fixed_source(stage=2, rows=3, variant="target_q4g64"),
        "target_m3_stage3": _fixed_source(stage=3, rows=3, variant="target_q4g64"),
    }


def whole_moe_launch_table() -> dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]]:
    """Describe the fixed grids without probing a runtime tensor."""

    return {
        "target_m1_stage1": ((256, 1, 1), (256, 1, 1)),
        "target_m2_stage1_projection": (
            (STAGE1_PROJECTION_THREADGROUPS * STAGE1_THREADS, 1, 1),
            (STAGE1_THREADS, 1, 1),
        ),
        "target_m2_stage1_finalizer": (
            (STAGE1_THREADS, 1, 1),
            (STAGE1_THREADS, 1, 1),
        ),
        "mtp_m1_stage1": ((256, 1, 1), (256, 1, 1)),
        "target_m1_stage2": ((STAGE2_THREADGROUPS * 128, 1, 1), (128, 1, 1)),
        "target_m2_stage2": ((STAGE2_THREADGROUPS * 128, 1, 1), (128, 1, 1)),
        "mtp_m1_stage2": ((STAGE2_THREADGROUPS * 128, 1, 1), (128, 1, 1)),
        "target_m1_stage3": ((STAGE3_THREADGROUPS * 128, 1, 1), (128, 1, 1)),
        "target_m2_stage3": ((STAGE3_THREADGROUPS * 128, 1, 1), (128, 1, 1)),
        "mtp_m1_stage3": ((STAGE3_THREADGROUPS * 128, 1, 1), (128, 1, 1)),
        "target_m2r1_stage2": ((STAGE2_THREADGROUPS * 128, 1, 1), (128, 1, 1)),
        "target_m2r1_stage3": ((STAGE3_THREADGROUPS * 128, 1, 1), (128, 1, 1)),
        "target_m3_stage1_projection": (
            (STAGE1_PROJECTION_THREADGROUPS * STAGE1_THREADS, 1, 1),
            (STAGE1_THREADS, 1, 1),
        ),
        "target_m3_stage1_finalizer": (
            (STAGE1_THREADS, 1, 1),
            (STAGE1_THREADS, 1, 1),
        ),
        "target_m3_stage2": ((STAGE2_THREADGROUPS * 128, 1, 1), (128, 1, 1)),
        "target_m3_stage3": ((STAGE3_THREADGROUPS * 128, 1, 1), (128, 1, 1)),
    }


def _build_kernel(
    key: str,
    *,
    input_names: list[str],
    output_names: list[str],
):
    kernel = _KERNELS.get(key)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=f"mtplx_a3b_whole_moe_{key}",
            input_names=input_names,
            output_names=output_names,
            source=all_whole_moe_sources()[key],
            ensure_row_contiguous=True,
        )
        _KERNELS[key] = kernel
    return kernel


_TARGET_STAGE1_INPUT_NAMES = [
    "value",
    "router_weight",
    "router_scales",
    "router_biases",
    "shared_gate_weight",
    "shared_gate_scales",
    "shared_gate_biases",
]
_MTP_STAGE1_INPUT_NAMES = ["value", "router_weight", "shared_gate_weight"]
_STAGE1_OUTPUT_NAMES = ["expert_ids", "route_scores", "shared_gate"]
_TARGET_M2_STAGE1_PROJECTION_OUTPUT_NAMES = ["router_logits", "shared_gate"]
_TARGET_M2_STAGE1_FINALIZER_INPUT_NAMES = ["router_logits"]
_TARGET_M2_STAGE1_FINALIZER_OUTPUT_NAMES = ["expert_ids", "route_scores"]
_TARGET_STAGE2_INPUT_NAMES = [
    "value",
    "expert_ids",
    "routed_gate_up_weight",
    "routed_gate_up_scales",
    "routed_gate_up_biases",
    "shared_gate_up_weight",
    "shared_gate_up_scales",
    "shared_gate_up_biases",
]
_MTP_STAGE2_INPUT_NAMES = [
    "value",
    "expert_ids",
    "routed_gate_up_weight",
    "routed_gate_up_scales",
    "routed_gate_up_biases",
    "shared_gate_up_weight",
]
_STAGE2_OUTPUT_NAMES = ["activations"]
_TARGET_STAGE3_INPUT_NAMES = [
    "activations",
    "expert_ids",
    "route_scores",
    "shared_gate",
    "routed_down_weight",
    "routed_down_scales",
    "routed_down_biases",
    "shared_down_weight",
    "shared_down_scales",
    "shared_down_biases",
]
_MTP_STAGE3_INPUT_NAMES = [
    "activations",
    "expert_ids",
    "route_scores",
    "shared_gate",
    "routed_down_weight",
    "routed_down_scales",
    "routed_down_biases",
    "shared_down_weight",
]
_STAGE3_OUTPUT_NAMES = ["output"]


def _build_target_m1_stage1_kernel():
    return _build_kernel(
        "target_m1_stage1",
        input_names=_TARGET_STAGE1_INPUT_NAMES,
        output_names=_STAGE1_OUTPUT_NAMES,
    )


def _build_target_m2_stage1_projection_kernel():
    return _build_kernel(
        "target_m2_stage1_projection",
        input_names=_TARGET_STAGE1_INPUT_NAMES,
        output_names=_TARGET_M2_STAGE1_PROJECTION_OUTPUT_NAMES,
    )


def _build_target_m2_stage1_finalizer_kernel():
    return _build_kernel(
        "target_m2_stage1_finalizer",
        input_names=_TARGET_M2_STAGE1_FINALIZER_INPUT_NAMES,
        output_names=_TARGET_M2_STAGE1_FINALIZER_OUTPUT_NAMES,
    )


def _build_mtp_m1_stage1_kernel():
    return _build_kernel(
        "mtp_m1_stage1",
        input_names=_MTP_STAGE1_INPUT_NAMES,
        output_names=_STAGE1_OUTPUT_NAMES,
    )


def _build_target_m1_stage2_kernel():
    return _build_kernel(
        "target_m1_stage2",
        input_names=_TARGET_STAGE2_INPUT_NAMES,
        output_names=_STAGE2_OUTPUT_NAMES,
    )


def _build_target_m2_stage2_kernel():
    return _build_kernel(
        "target_m2_stage2",
        input_names=_TARGET_STAGE2_INPUT_NAMES,
        output_names=_STAGE2_OUTPUT_NAMES,
    )


def _build_target_m2r1_stage2_kernel():
    return _build_kernel(
        "target_m2r1_stage2",
        input_names=_TARGET_STAGE2_INPUT_NAMES,
        output_names=_STAGE2_OUTPUT_NAMES,
    )


def _build_mtp_m1_stage2_kernel():
    return _build_kernel(
        "mtp_m1_stage2",
        input_names=_MTP_STAGE2_INPUT_NAMES,
        output_names=_STAGE2_OUTPUT_NAMES,
    )


def _build_target_m1_stage3_kernel():
    return _build_kernel(
        "target_m1_stage3",
        input_names=_TARGET_STAGE3_INPUT_NAMES,
        output_names=_STAGE3_OUTPUT_NAMES,
    )


def _build_target_m2_stage3_kernel():
    return _build_kernel(
        "target_m2_stage3",
        input_names=_TARGET_STAGE3_INPUT_NAMES,
        output_names=_STAGE3_OUTPUT_NAMES,
    )


def _build_target_m2r1_stage3_kernel():
    return _build_kernel(
        "target_m2r1_stage3",
        input_names=_TARGET_STAGE3_INPUT_NAMES,
        output_names=_STAGE3_OUTPUT_NAMES,
    )


def _build_mtp_m1_stage3_kernel():
    return _build_kernel(
        "mtp_m1_stage3",
        input_names=_MTP_STAGE3_INPUT_NAMES,
        output_names=_STAGE3_OUTPUT_NAMES,
    )


def _build_target_m3_stage1_projection_kernel():
    return _build_kernel(
        "target_m3_stage1_projection",
        input_names=_TARGET_STAGE1_INPUT_NAMES,
        output_names=_TARGET_M2_STAGE1_PROJECTION_OUTPUT_NAMES,
    )


def _build_target_m3_stage1_finalizer_kernel():
    return _build_kernel(
        "target_m3_stage1_finalizer",
        input_names=_TARGET_M2_STAGE1_FINALIZER_INPUT_NAMES,
        output_names=_TARGET_M2_STAGE1_FINALIZER_OUTPUT_NAMES,
    )


def _build_target_m3_stage2_kernel():
    return _build_kernel(
        "target_m3_stage2",
        input_names=_TARGET_STAGE2_INPUT_NAMES,
        output_names=_STAGE2_OUTPUT_NAMES,
    )


def _build_target_m3_stage3_kernel():
    return _build_kernel(
        "target_m3_stage3",
        input_names=_TARGET_STAGE3_INPUT_NAMES,
        output_names=_STAGE3_OUTPUT_NAMES,
    )


def _launch_target_stage1(
    kernel: Any,
    value: Any,
    binding: Any,
    *,
    rows: int,
):
    router = binding.router
    shared_gate = binding.shared_scalar_gate
    return kernel(
        inputs=[
            value,
            router.weight,
            router.scales,
            router.biases,
            shared_gate.weight,
            shared_gate.scales,
            shared_gate.biases,
        ],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, 8), (rows, 8), (rows, 1)],
        output_dtypes=[mx.uint32, mx.bfloat16, mx.bfloat16],
    )


def _launch_mtp_stage1(kernel: Any, value: Any, binding: Any):
    return kernel(
        inputs=[
            value,
            binding.router.weight,
            binding.shared_scalar_gate.weight,
        ],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 8), (1, 8), (1, 1)],
        output_dtypes=[mx.uint32, mx.bfloat16, mx.bfloat16],
    )


def _launch_target_m2_stage1(
    projection_kernel: Any,
    finalizer_kernel: Any,
    value: Any,
    binding: Any,
    *,
    rows: int = 2,
):
    router = binding.router
    shared_gate_projection = binding.shared_scalar_gate
    router_logits, shared_gate = projection_kernel(
        inputs=[
            value,
            router.weight,
            router.scales,
            router.biases,
            shared_gate_projection.weight,
            shared_gate_projection.scales,
            shared_gate_projection.biases,
        ],
        grid=(STAGE1_PROJECTION_THREADGROUPS * STAGE1_THREADS, 1, 1),
        threadgroup=(STAGE1_THREADS, 1, 1),
        output_shapes=[(rows, EXPERTS), (rows, 1)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    expert_ids, route_scores = finalizer_kernel(
        inputs=[router_logits],
        grid=(STAGE1_THREADS, 1, 1),
        threadgroup=(STAGE1_THREADS, 1, 1),
        output_shapes=[(rows, TOP_K), (rows, TOP_K)],
        output_dtypes=[mx.uint32, mx.bfloat16],
    )
    return expert_ids, route_scores, shared_gate


def target_m1_stage1(value: Any, binding: Any):
    """Launch fixed target M1 route and shared-gate ownership."""

    return _launch_target_stage1(
        _build_target_m1_stage1_kernel(),
        value,
        binding,
        rows=1,
    )


def target_m2_stage1(value: Any, binding: Any):
    """Launch fixed target M2 route and shared-gate ownership."""

    return _launch_target_m2_stage1(
        _build_target_m2_stage1_projection_kernel(),
        _build_target_m2_stage1_finalizer_kernel(),
        value,
        binding,
    )


def target_m3_stage1(value: Any, binding: Any):
    """Launch the 3-row (k=2 verify) target route and shared-gate ownership."""

    return _launch_target_m2_stage1(
        _build_target_m3_stage1_projection_kernel(),
        _build_target_m3_stage1_finalizer_kernel(),
        value,
        binding,
        rows=3,
    )


def mtp_m1_stage1(value: Any, binding: Any):
    """Launch fixed MTP M1 route and shared-gate ownership."""

    return _launch_mtp_stage1(_build_mtp_m1_stage1_kernel(), value, binding)


def _target_stage2_inputs(value: Any, expert_ids: Any, binding: Any) -> list[Any]:
    routed_gate_up = binding.routed_gate_up
    shared_gate_up = binding.shared_gate_up
    return [
        value,
        expert_ids,
        routed_gate_up.weight,
        routed_gate_up.scales,
        routed_gate_up.biases,
        shared_gate_up.weight,
        shared_gate_up.scales,
        shared_gate_up.biases,
    ]


def _launch_target_stage2(
    kernel: Any,
    value: Any,
    expert_ids: Any,
    binding: Any,
    *,
    rows: int,
):
    (activations,) = kernel(
        inputs=_target_stage2_inputs(value, expert_ids, binding),
        grid=(STAGE2_THREADGROUPS * TILED_THREADS, 1, 1),
        threadgroup=(TILED_THREADS, 1, 1),
        output_shapes=[(rows, ACTIVATION_SLOTS, INTERMEDIATE)],
        output_dtypes=[mx.bfloat16],
    )
    return activations


def _launch_mtp_stage2(
    kernel: Any,
    value: Any,
    expert_ids: Any,
    binding: Any,
):
    routed_gate_up = binding.routed_gate_up
    (activations,) = kernel(
        inputs=[
            value,
            expert_ids,
            routed_gate_up.weight,
            routed_gate_up.scales,
            routed_gate_up.biases,
            binding.shared_gate_up.weight,
        ],
        grid=(STAGE2_THREADGROUPS * TILED_THREADS, 1, 1),
        threadgroup=(TILED_THREADS, 1, 1),
        output_shapes=[(1, ACTIVATION_SLOTS, INTERMEDIATE)],
        output_dtypes=[mx.bfloat16],
    )
    return activations


def target_m1_stage2(value: Any, expert_ids: Any, binding: Any):
    """Launch fixed BF16 target M1 `[1,9,512]` activation ownership."""

    return _launch_target_stage2(
        _build_target_m1_stage2_kernel(), value, expert_ids, binding, rows=1
    )


def target_m2_stage2(value: Any, expert_ids: Any, binding: Any):
    """Launch fixed BF16 target M2 `[2,9,512]` activation ownership."""

    return _launch_target_stage2(
        _build_target_m2_stage2_kernel(), value, expert_ids, binding, rows=2
    )


def target_m2r1_stage2(value: Any, expert_ids: Any, binding: Any):
    """Launch the M2-arithmetic stage2 at ROWS=1 (bit-parity decode route)."""

    return _launch_target_stage2(
        _build_target_m2r1_stage2_kernel(), value, expert_ids, binding, rows=1
    )


def target_m3_stage2(value: Any, expert_ids: Any, binding: Any):
    """Launch fixed BF16 target M3 `[3,9,512]` activation ownership (k=2)."""

    return _launch_target_stage2(
        _build_target_m3_stage2_kernel(), value, expert_ids, binding, rows=3
    )


def mtp_m1_stage2(value: Any, expert_ids: Any, binding: Any):
    """Launch fixed BF16 MTP M1 `[1,9,512]` activation ownership."""

    return _launch_mtp_stage2(
        _build_mtp_m1_stage2_kernel(), value, expert_ids, binding
    )


def _target_stage3_inputs(
    activations: Any,
    expert_ids: Any,
    route_scores: Any,
    shared_gate: Any,
    binding: Any,
) -> list[Any]:
    routed_down = binding.routed_down
    shared_down = binding.shared_down
    return [
        activations,
        expert_ids,
        route_scores,
        shared_gate,
        routed_down.weight,
        routed_down.scales,
        routed_down.biases,
        shared_down.weight,
        shared_down.scales,
        shared_down.biases,
    ]


def _launch_target_stage3(
    kernel: Any,
    activations: Any,
    expert_ids: Any,
    route_scores: Any,
    shared_gate: Any,
    binding: Any,
    *,
    rows: int,
):
    (output,) = kernel(
        inputs=_target_stage3_inputs(
            activations, expert_ids, route_scores, shared_gate, binding
        ),
        grid=(STAGE3_THREADGROUPS * TILED_THREADS, 1, 1),
        threadgroup=(TILED_THREADS, 1, 1),
        output_shapes=[(rows, HIDDEN)],
        output_dtypes=[mx.bfloat16],
    )
    return output


def _launch_mtp_stage3(
    kernel: Any,
    activations: Any,
    expert_ids: Any,
    route_scores: Any,
    shared_gate: Any,
    binding: Any,
):
    routed_down = binding.routed_down
    (output,) = kernel(
        inputs=[
            activations,
            expert_ids,
            route_scores,
            shared_gate,
            routed_down.weight,
            routed_down.scales,
            routed_down.biases,
            binding.shared_down.weight,
        ],
        grid=(STAGE3_THREADGROUPS * TILED_THREADS, 1, 1),
        threadgroup=(TILED_THREADS, 1, 1),
        output_shapes=[(1, HIDDEN)],
        output_dtypes=[mx.bfloat16],
    )
    return output


def target_m1_stage3(
    activations: Any,
    expert_ids: Any,
    route_scores: Any,
    shared_gate: Any,
    binding: Any,
):
    """Launch fixed target M1 output ownership."""

    return _launch_target_stage3(
        _build_target_m1_stage3_kernel(),
        activations,
        expert_ids,
        route_scores,
        shared_gate,
        binding,
        rows=1,
    )


def target_m2_stage3(
    activations: Any,
    expert_ids: Any,
    route_scores: Any,
    shared_gate: Any,
    binding: Any,
):
    """Launch fixed row-paired target M2 output ownership."""

    return _launch_target_stage3(
        _build_target_m2_stage3_kernel(),
        activations,
        expert_ids,
        route_scores,
        shared_gate,
        binding,
        rows=2,
    )


def target_m3_stage3(
    activations: Any,
    expert_ids: Any,
    route_scores: Any,
    shared_gate: Any,
    binding: Any,
):
    """Launch the row-tripled target M3 output ownership (k=2 verify)."""

    return _launch_target_stage3(
        _build_target_m3_stage3_kernel(),
        activations,
        expert_ids,
        route_scores,
        shared_gate,
        binding,
        rows=3,
    )


def target_m2r1_stage3(
    activations: Any,
    expert_ids: Any,
    route_scores: Any,
    shared_gate: Any,
    binding: Any,
):
    """Launch the M2-arithmetic stage3 at ROWS=1 (bit-parity decode route)."""

    return _launch_target_stage3(
        _build_target_m2r1_stage3_kernel(),
        activations,
        expert_ids,
        route_scores,
        shared_gate,
        binding,
        rows=1,
    )


def mtp_m1_stage3(
    activations: Any,
    expert_ids: Any,
    route_scores: Any,
    shared_gate: Any,
    binding: Any,
):
    """Launch fixed MTP M1 output ownership."""

    return _launch_mtp_stage3(
        _build_mtp_m1_stage3_kernel(),
        activations,
        expert_ids,
        route_scores,
        shared_gate,
        binding,
    )


def bind_target_m1_stage3(binding: Any):
    """Prebind the exact target M1 fused-down kernel at installation."""

    kernel = _build_target_m1_stage3_kernel()

    def call(activations, expert_ids, route_scores, shared_gate):
        return _launch_target_stage3(
            kernel,
            activations,
            expert_ids,
            route_scores,
            shared_gate,
            binding,
            rows=1,
        )

    return call


def bind_target_m2_stage3(binding: Any):
    """Prebind the exact row-paired target M2 fused-down kernel."""

    kernel = _build_target_m2_stage3_kernel()

    def call(activations, expert_ids, route_scores, shared_gate):
        return _launch_target_stage3(
            kernel,
            activations,
            expert_ids,
            route_scores,
            shared_gate,
            binding,
            rows=2,
        )

    return call


def bind_target_m3_stage3(binding: Any):
    """Prebind the row-tripled target M3 fused-down kernel (k=2 verify)."""

    kernel = _build_target_m3_stage3_kernel()

    def call(activations, expert_ids, route_scores, shared_gate):
        return _launch_target_stage3(
            kernel,
            activations,
            expert_ids,
            route_scores,
            shared_gate,
            binding,
            rows=3,
        )

    return call


def bind_mtp_m1_stage3(binding: Any):
    """Prebind the exact MTP M1 fused-down kernel at installation."""

    kernel = _build_mtp_m1_stage3_kernel()

    def call(activations, expert_ids, route_scores, shared_gate):
        return _launch_mtp_stage3(
            kernel,
            activations,
            expert_ids,
            route_scores,
            shared_gate,
            binding,
        )

    return call


def bind_target_m1(binding: Any):
    """Bind the three fixed target M1 kernels once at installation."""

    stage1_kernel = _build_target_m1_stage1_kernel()
    stage2_kernel = _build_target_m1_stage2_kernel()
    stage3_kernel = _build_target_m1_stage3_kernel()

    def call(value: Any):
        expert_ids, route_scores, shared_gate = _launch_target_stage1(
            stage1_kernel, value, binding, rows=1
        )
        activations = _launch_target_stage2(
            stage2_kernel, value, expert_ids, binding, rows=1
        )
        output = _launch_target_stage3(
            stage3_kernel,
            activations,
            expert_ids,
            route_scores,
            shared_gate,
            binding,
            rows=1,
        )
        return output.reshape(*value.shape)

    return call


def target_folded_stage2_header(*, stream_hint: bool | None = None) -> str:
    """Header for folded ``stage1_finalizer + stage2`` (cuts 4 -> 3 dispatches/layer)."""

    return (
        "#include <metal_simdgroup>\n"
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        + stream_load_metal_header(stream_hint)
    )


def target_folded_stage2_source(*, rows: int) -> str:
    """Fold exact softmax + stable top-8 + renorm into paired stage-2 gate+up+SwiGLU.

    Eliminates the separate ``target_m{2,3}_stage1_finalizer`` dispatch
    (``4 -> 3`` launches/layer, ``-40`` dispatches/round on 40-layer 35B-A3B)
    while reproducing the exact FP32-accumulated softmax, higher-index tie
    break, BF16/FP16 renormalization, and paired single-pass ``gate+up``
    arithmetic with streaming ``uint2`` routed weight loads (128 threads/TG).
    """

    rows_i = int(rows)
    if rows_i not in (2, 3):
        raise ValueError(f"target_folded_stage2_source supports rows in (2, 3); got {rows_i}")
    return _source_preamble(rows=rows_i) + _METAL["target_folded_stage2_source"]


def _build_target_folded_stage2_kernel(rows: int):
    use_hint = stream_weight_hint_enabled()
    key = f"target_m{int(rows)}_stage2_folded_{int(use_hint)}"
    kernel = _KERNELS.get(key)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name=f"mtplx_a3b_whole_moe_{key}",
            input_names=[
                "value",
                "router_logits",
                "routed_gate_up_weight",
                "routed_gate_up_scales",
                "routed_gate_up_biases",
                "shared_gate_up_weight",
                "shared_gate_up_scales",
                "shared_gate_up_biases",
            ],
            output_names=["activations", "expert_ids", "route_scores"],
            header=target_folded_stage2_header(stream_hint=use_hint),
            source=target_folded_stage2_source(rows=rows),
            ensure_row_contiguous=True,
        )
        _KERNELS[key] = kernel
    return kernel


def bind_target_m2_folded(binding: Any):
    """Bind the 3-dispatch folded target M2 route (cuts finalizer launch, -40/rd)."""

    stage1_projection_kernel = _build_target_m2_stage1_projection_kernel()
    folded_stage2_kernel = _build_target_folded_stage2_kernel(rows=2)
    stage3_kernel = _build_target_m2_stage3_kernel()
    router = binding.router
    shared_gate_proj = binding.shared_scalar_gate
    rgu = binding.routed_gate_up
    sgu = binding.shared_gate_up

    def call(value: Any):
        router_logits, shared_gate = stage1_projection_kernel(
            inputs=[
                value,
                router.weight,
                router.scales,
                router.biases,
                shared_gate_proj.weight,
                shared_gate_proj.scales,
                shared_gate_proj.biases,
            ],
            grid=(STAGE1_PROJECTION_THREADGROUPS * STAGE1_THREADS, 1, 1),
            threadgroup=(STAGE1_THREADS, 1, 1),
            output_shapes=[(2, EXPERTS), (2, 1)],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        activations, expert_ids, route_scores = folded_stage2_kernel(
            inputs=[
                value,
                router_logits,
                rgu.weight,
                rgu.scales,
                rgu.biases,
                sgu.weight,
                sgu.scales,
                sgu.biases,
            ],
            grid=(STAGE2_THREADGROUPS * TILED_THREADS, 1, 1),
            threadgroup=(TILED_THREADS, 1, 1),
            output_shapes=[(2 * ACTIVATION_SLOTS, INTERMEDIATE), (2, TOP_K), (2, TOP_K)],
            output_dtypes=[mx.bfloat16, mx.uint32, mx.bfloat16],
        )
        output = _launch_target_stage3(
            stage3_kernel,
            activations,
            expert_ids,
            route_scores,
            shared_gate,
            binding,
            rows=2,
        )
        return output.reshape(1, 2, 2048)

    return call


def bind_target_m3_folded(binding: Any):
    """Bind the 3-dispatch folded target M3 route (cuts finalizer launch, -40/rd)."""

    stage1_projection_kernel = _build_target_m3_stage1_projection_kernel()
    folded_stage2_kernel = _build_target_folded_stage2_kernel(rows=3)
    stage3_kernel = _build_target_m3_stage3_kernel()
    router = binding.router
    shared_gate_proj = binding.shared_scalar_gate
    rgu = binding.routed_gate_up
    sgu = binding.shared_gate_up

    def call(value: Any):
        router_logits, shared_gate = stage1_projection_kernel(
            inputs=[
                value,
                router.weight,
                router.scales,
                router.biases,
                shared_gate_proj.weight,
                shared_gate_proj.scales,
                shared_gate_proj.biases,
            ],
            grid=(STAGE1_PROJECTION_THREADGROUPS * STAGE1_THREADS, 1, 1),
            threadgroup=(STAGE1_THREADS, 1, 1),
            output_shapes=[(3, EXPERTS), (3, 1)],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        activations, expert_ids, route_scores = folded_stage2_kernel(
            inputs=[
                value,
                router_logits,
                rgu.weight,
                rgu.scales,
                rgu.biases,
                sgu.weight,
                sgu.scales,
                sgu.biases,
            ],
            grid=(STAGE2_THREADGROUPS * TILED_THREADS, 1, 1),
            threadgroup=(TILED_THREADS, 1, 1),
            output_shapes=[(3 * ACTIVATION_SLOTS, INTERMEDIATE), (3, TOP_K), (3, TOP_K)],
            output_dtypes=[mx.bfloat16, mx.uint32, mx.bfloat16],
        )
        output = _launch_target_stage3(
            stage3_kernel,
            activations,
            expert_ids,
            route_scores,
            shared_gate,
            binding,
            rows=3,
        )
        return output.reshape(1, 3, 2048)

    return call


def bind_target_m2(binding: Any):
    """Bind the row-paired target M2 kernels (3 dispatches when folded, else 4)."""

    if env_bool(FOLD_STAGE1_ENV, default=False):
        return bind_target_m2_folded(binding)
    stage1_projection_kernel = _build_target_m2_stage1_projection_kernel()
    stage1_finalizer_kernel = _build_target_m2_stage1_finalizer_kernel()
    stage2_kernel = _build_target_m2_stage2_kernel()
    stage3_kernel = _build_target_m2_stage3_kernel()

    def call(value: Any):
        expert_ids, route_scores, shared_gate = _launch_target_m2_stage1(
            stage1_projection_kernel,
            stage1_finalizer_kernel,
            value,
            binding,
        )
        activations = _launch_target_stage2(
            stage2_kernel, value, expert_ids, binding, rows=2
        )
        output = _launch_target_stage3(
            stage3_kernel,
            activations,
            expert_ids,
            route_scores,
            shared_gate,
            binding,
            rows=2,
        )
        return output.reshape(1, 2, 2048)

    return call


def bind_target_m3(binding: Any):
    """Bind the row-tripled target M3 kernels (3 dispatches when folded, else 4)."""

    if env_bool(FOLD_STAGE1_ENV, default=False):
        return bind_target_m3_folded(binding)
    stage1_projection_kernel = _build_target_m3_stage1_projection_kernel()
    stage1_finalizer_kernel = _build_target_m3_stage1_finalizer_kernel()
    stage2_kernel = _build_target_m3_stage2_kernel()
    stage3_kernel = _build_target_m3_stage3_kernel()

    def call(value: Any):
        expert_ids, route_scores, shared_gate = _launch_target_m2_stage1(
            stage1_projection_kernel,
            stage1_finalizer_kernel,
            value,
            binding,
            rows=3,
        )
        activations = _launch_target_stage2(
            stage2_kernel, value, expert_ids, binding, rows=3
        )
        output = _launch_target_stage3(
            stage3_kernel,
            activations,
            expert_ids,
            route_scores,
            shared_gate,
            binding,
            rows=3,
        )
        return output.reshape(1, 3, 2048)

    return call


def bind_mtp_m1(binding: Any):
    """Bind the three fixed MTP M1 kernels once at installation."""

    stage1_kernel = _build_mtp_m1_stage1_kernel()
    stage2_kernel = _build_mtp_m1_stage2_kernel()
    stage3_kernel = _build_mtp_m1_stage3_kernel()

    def call(value: Any):
        expert_ids, route_scores, shared_gate = _launch_mtp_stage1(
            stage1_kernel, value, binding
        )
        activations = _launch_mtp_stage2(
            stage2_kernel, value, expert_ids, binding
        )
        output = _launch_mtp_stage3(
            stage3_kernel,
            activations,
            expert_ids,
            route_scores,
            shared_gate,
            binding,
        )
        return output.reshape(*value.shape)

    return call
