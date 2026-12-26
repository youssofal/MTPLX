# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native ReplaySite cache-only MTP history advance for Qwen4 / Flash-Next.

On Qwen4 / Qwen3.8-Flash-Next trunks (``mtplx.models.qwen4_exp``), committed
MTP history reconciliation after every verify round used to:

1. Trim the MTP ``QSACache`` back to ``cycle_offset + 1`` (dispatching tail
   zero-fill slice updates across ``raw_keys`` and ``pooled``), and
2. Run eager ``Qwen4ExpMTP.fuse_and_run_history`` in Python for the ``W``
   newly verified rows — which in ``ar_decode`` phase executed the ENTIRE last
   MTP layer (Q projection, QSA indexer query + scoring + top-k + mask, full
   SDPA over KV history, attention gate + ``o_proj``, ``mlp_hyper_connection``,
   and the 256/512-expert ``SparseMoeBlock``) only to discard its output hidden
   and keep the KV + indexer cache writes.

This module eliminates that overhead in two complementary ways:

* **Cache-only last-layer advance (:func:`advance_mtp_layers_cache_only`):**
  For the final MTP layer (the sole layer on both ``Qwen4-35B-A3B`` and
  ``Qwen3.8-Flash-Next``), only the statements that write ``QSACache`` run:
  ``embed_tokens`` -> ``pre_fc_norm`` / ``fc`` input preparation ->
  ``attn_hyper_connection`` -> ``k_proj`` / ``v_proj`` / ``index_qk_proj``
  (or ``qkv_fused``) -> 1-launch bit-exact ``k_norm`` + partial RoPE ->
  ``write_raw`` + ``_extend_pooled`` + ``kv.update_and_fetch``. Every skipped
  op (indexer query/scoring/selection, SDPA, ``o_proj``, MoE/MLP) has zero
  effect on ``QSACache`` state, so every written bit of ``kv.keys``,
  ``kv.values``, ``raw_keys``, and ``pooled`` is 0-ULP bit-identical to stock
  ``fuse_and_run_history``.
* **Fused into ``ReplaySite("qwen4.draft")`` AND standalone
  ``ReplaySite("qwen4.mtp_advance")``:**
  :class:`mtplx.qwen4_draft_program.Qwen4DraftProgram` folds ``W`` committed
  advance rows directly ahead of ``D`` speculative draft steps inside ONE
  native Metal command buffer (zero eager Python, zero host sync between
  advance and draft). :class:`Qwen4MtpAdvanceProgram` provides the standalone
  native ``ReplaySite("qwen4.mtp_advance")`` for arbitrary ``W = 1..16``
  (copy-spec windows, prompt-tail advance, final-pending commit, or fallback
  flushes).
"""

from __future__ import annotations

import math
import os
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Sequence

import mlx.core as mx
import numpy as np

from .attention_context import vision_rope_state
from .compile_state import compiled_step_body
from .engine import sites_qwen4
from .engine.site import ReplaySite, load_early
from .graphbank import TensorOffsetKVCache, TensorOffsetQSACache
from .qsa_mtp_precompute import MTPIndexerReplayPlan, precompute_mtp_indexer_replay

SWITCH = "MTPLX_QWEN4_MTP_ADVANCE"
NATIVE_SWITCH = "MTPLX_QWEN4_MTP_ADVANCE_NATIVE"
ADVANCE_SITE = "qwen4.mtp_advance"
HISTORY_STEP = 4096
MAX_WINDOW = 16

_SITE_ATTRIBUTE = "_mtplx_qwen4_native_mtp_advance_site"
_EXTRA_PINS_ATTRIBUTE = "_mtplx_qwen4_mtp_advance_extra_pins"

_TRUTHY = frozenset({"1", "on", "true", "yes"})
_FALSY = frozenset({"0", "off", "false", "no"})

_REPORT: dict[str, Any] = {
    "advances": 0,
    "rows": 0,
    "native_advances": 0,
    "compiled_advances": 0,
    "fast_rewinds": 0,
    "trim_rewinds": 0,
    "declined": {},
    "windows": {},
}


def enabled() -> bool:
    """True when ``MTPLX_QWEN4_MTP_ADVANCE`` is on (or unset while ``MTPLX_QWEN4_DRAFT_PROGRAM`` is on)."""

    raw = os.environ.get(SWITCH, "").strip().lower()
    if raw:
        return raw in _TRUTHY
    return os.environ.get("MTPLX_QWEN4_DRAFT_PROGRAM", "").strip().lower() in _TRUTHY


def native_enabled() -> bool:
    """True when native ``ReplaySite("qwen4.mtp_advance")`` execution is allowed (default True)."""

    raw = os.environ.get(NATIVE_SWITCH, "").strip().lower()
    if not raw:
        return True
    return raw not in _FALSY


def report() -> dict[str, Any]:
    """Process-wide counters for ``Qwen4MtpAdvanceProgram``."""

    return {
        "advances": int(_REPORT["advances"]),
        "rows": int(_REPORT["rows"]),
        "native_advances": int(_REPORT["native_advances"]),
        "compiled_advances": int(_REPORT["compiled_advances"]),
        "fast_rewinds": int(_REPORT["fast_rewinds"]),
        "trim_rewinds": int(_REPORT["trim_rewinds"]),
        "declined": dict(_REPORT["declined"]),
        "windows": dict(_REPORT["windows"]),
    }


def reset_report() -> None:
    """Reset process counters (tests and benchmarks)."""

    _REPORT["advances"] = 0
    _REPORT["rows"] = 0
    _REPORT["native_advances"] = 0
    _REPORT["compiled_advances"] = 0
    _REPORT["fast_rewinds"] = 0
    _REPORT["trim_rewinds"] = 0
    _REPORT["declined"].clear()
    _REPORT["windows"].clear()


def _decline(reason: str) -> None:
    bucket = _REPORT["declined"]
    bucket[reason] = bucket.get(reason, 0) + 1
    return None


def _history_step(default: int = HISTORY_STEP) -> int:
    raw = os.environ.get("MTPLX_QWEN4_DRAFT_PROGRAM_HISTORY_STEP", "").strip()
    try:
        return max(16, int(raw)) if raw else default
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# Shared QSA pinning, buffer normalization & vision M-RoPE helpers
# ---------------------------------------------------------------------------


def extract_text_model(rt: Any) -> Any:
    model = getattr(rt, "model", None)
    if model is None:
        return None
    return getattr(model, "language_model", model)


def collect_arrays(obj: Any, seen: set[int], out: list[mx.array]) -> None:
    if obj is None:
        return
    if hasattr(obj, "nbytes") and isinstance(obj, mx.array):
        key = id(obj)
        if key not in seen:
            seen.add(key)
            out.append(obj)
        return
    if isinstance(obj, (tuple, list)):
        for item in obj:
            collect_arrays(item, seen, out)
        return
    if isinstance(obj, dict):
        for value in obj.values():
            collect_arrays(value, seen, out)
        return
    if hasattr(obj, "parameters"):
        from mlx.utils import tree_flatten

        for _name, value in tree_flatten(obj.parameters()):
            if isinstance(value, mx.array) and id(value) not in seen:
                seen.add(id(value))
                out.append(value)
    if hasattr(obj, "named_modules"):
        for _mname, sub in obj.named_modules():
            for attr in (
                "_q8_verify_pack",
                "_v3_pack",
                "_mtplx_hc_mixer_row",
                "_inv_freq",
                "_mrope_axes",
                "_ids",
            ):
                collect_arrays(getattr(sub, attr, None), seen, out)
            inner_head = getattr(sub, "head", None)
            if inner_head is not None and inner_head is not sub:
                collect_arrays(inner_head, seen, out)
    else:
        for attr in (
            "_q8_verify_pack",
            "_v3_pack",
            "_mtplx_hc_mixer_row",
            "_inv_freq",
            "_mrope_axes",
            "_ids",
            "head",
            "weight",
            "scales",
            "biases",
            "bias",
        ):
            val = getattr(obj, attr, None)
            if val is not None and val is not obj:
                collect_arrays(val, seen, out)


def collect_mtp_pins(
    rt: Any,
    *,
    extra_attr: str = _EXTRA_PINS_ATTRIBUTE,
    include_lm_head: bool = False,
) -> list[mx.array]:
    """Every read-only array bound by Qwen4 MTP advance / draft programs."""

    if rt is None:
        return []
    arrays: list[mx.array] = []
    seen: set[int] = set()
    for arr in sites_qwen4.model_arrays(rt):
        if isinstance(arr, mx.array) and id(arr) not in seen:
            seen.add(id(arr))
            arrays.append(arr)
    text = extract_text_model(rt)
    if text is not None:
        collect_arrays(text, seen, arrays)
        mtp = getattr(text, "mtp", None)
        mtp_start = len(arrays)
        collect_arrays(mtp, seen, arrays)
        if mtp is not None and hasattr(mtp, "parameters"):
            from mlx.utils import tree_flatten

            mtp_params = [
                v for _k, v in tree_flatten(mtp.parameters()) if isinstance(v, mx.array)
            ]
            if mtp_params:
                mx.eval(*mtp_params)
            for v in mtp_params:
                if id(v) not in seen:
                    seen.add(id(v))
                    arrays.append(v)
        if len(arrays) > mtp_start:
            mx.eval(*arrays[mtp_start:])
        inner_model = getattr(text, "model", None)
        if inner_model is not None:
            collect_arrays(getattr(inner_model, "embed_tokens", None), seen, arrays)
        if include_lm_head:
            for attr in (
                "_mtplx_frspec_draft_head",
                "_mtplx_frspec_ids",
                "_mtplx_draft_lm_head",
                "_mtplx_frspec_saved_head",
                "lm_head",
            ):
                collect_arrays(getattr(text, attr, None), seen, arrays)
    extra = getattr(rt, extra_attr, None)
    if extra is not None:
        collect_arrays(extra, seen, arrays)
    return arrays


def collect_mtp_live_pins(
    rt: Any,
    *,
    extra_attr: str = _EXTRA_PINS_ATTRIBUTE,
) -> list[mx.array]:
    """Persistent operands and lazily populated packs pinned before each recording."""

    arrays: list[mx.array] = []
    seen: set[int] = set()
    for arr in sites_qwen4.persistent_operands():
        if isinstance(arr, mx.array) and id(arr) not in seen:
            seen.add(id(arr))
            arrays.append(arr)
    try:
        from .kernels import hc_verify_read

        sig_table = hc_verify_read._STATE.get("sigmoid")
        if isinstance(sig_table, mx.array) and id(sig_table) not in seen:
            seen.add(id(sig_table))
            arrays.append(sig_table)
    except Exception:  # noqa: BLE001
        pass
    if rt is not None:
        text = extract_text_model(rt)
        mtp = getattr(text, "mtp", None) if text is not None else None
        if mtp is not None and hasattr(mtp, "named_modules"):
            for _mname, sub in mtp.named_modules():
                for attr in (
                    "_v3_pack",
                    "_q8_verify_pack",
                    "_mtplx_hc_mixer_row",
                    "_inv_freq",
                    "_mrope_axes",
                ):
                    collect_arrays(getattr(sub, attr, None), seen, arrays)
        extra = getattr(rt, extra_attr, None)
        if extra is not None:
            collect_arrays(extra, seen, arrays)
    return arrays


def warm_mtp_lazy_kernels(mtp: Any) -> None:
    """Warm lazy first-use GPU probes OUTSIDE ``mx.compile`` so tracing never evals."""

    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return
    for _mname, sub in mtp.named_modules():
        if hasattr(sub, "_v3_read_applies") and "block_inject_weight" in sub:
            try:
                w = sub.hc_norm.weight
                dummy = mx.zeros((1, 1, sub.hc_count * sub.hidden_size), dtype=w.dtype)
                sub._v3_read_applies(dummy)
            except Exception:  # noqa: BLE001 - best-effort pre-warm
                pass
    try:
        from .kernels import launch_cuts

        for cut_name in (
            "hc_v3_pending",
            "qsa_q_heads",
            "qsa_idx_f32",
            "qsa_pooled_inplace",
            "qsa_epilogue_row",
        ):
            if launch_cuts.requested(cut_name):
                launch_cuts.serves(cut_name)
    except Exception:  # noqa: BLE001 - best-effort pre-warm
        pass


def materialize_mtp_params(text: Any, mtp: Any, *, include_lm_head: bool = False) -> None:
    """Materialize lazy sanitized MTP/embed(/head) weights before tracing."""

    from mlx.utils import tree_flatten

    mods: list[Any] = [
        mtp,
        getattr(getattr(text, "model", None), "embed_tokens", None),
    ]
    if include_lm_head:
        mods.extend(
            (
                getattr(text, "lm_head", None),
                getattr(text, "_mtplx_frspec_draft_head", None),
                getattr(text, "_mtplx_draft_lm_head", None),
            )
        )
    to_materialize: list[mx.array] = []
    seen_m: set[int] = set()
    for mod in mods:
        if mod is not None and hasattr(mod, "parameters"):
            for _k, val in tree_flatten(mod.parameters()):
                if isinstance(val, mx.array) and id(val) not in seen_m:
                    seen_m.add(id(val))
                    to_materialize.append(val)
    if to_materialize:
        mx.eval(*to_materialize)


def _resize_axis(arr: mx.array, target: int, axis: int) -> mx.array:
    current = int(arr.shape[axis])
    if current == target:
        return mx.contiguous(arr)
    if current > target:
        slices = [slice(None)] * arr.ndim
        slices[axis] = slice(0, target)
        return mx.contiguous(arr[tuple(slices)])
    pad_shape = list(arr.shape)
    pad_shape[axis] = target - current
    zeros = mx.broadcast_to(mx.array(0, dtype=arr.dtype), tuple(pad_shape))
    return mx.contiguous(mx.concatenate([arr, zeros], axis=axis))


_DEFAULT_COMPILED_CACHE_LIMIT = 96
_COARSE_CAPACITY_BUCKETS: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384)


def _compiled_cache_limit() -> int:
    raw = os.environ.get("MTPLX_NATIVE_ENGINE_PROGRAMS", "").strip()
    try:
        val = int(raw) if raw else _DEFAULT_COMPILED_CACHE_LIMIT
    except ValueError:
        val = _DEFAULT_COMPILED_CACHE_LIMIT
    return max(16, val)


def _lru_cache_put(store: OrderedDict[Any, Any], key: Any, value: Any, *, max_entries: int | None = None) -> None:
    limit = _compiled_cache_limit() if max_entries is None else max(1, int(max_entries))
    store[key] = value
    store.move_to_end(key)
    while len(store) > limit:
        store.popitem(last=False)


def _align_up(value: int, quantum: int) -> int:
    return ((max(1, int(value)) + quantum - 1) // quantum) * quantum


def _bucket_for_needed(need: int, *, quantum: int, history_step: int) -> int:
    """Map ``need`` onto coarse power-of-2 / verify-aligned capacity buckets."""

    h_step = _align_up(max(quantum, int(history_step) if int(history_step) > 0 else HISTORY_STEP), quantum)
    # Honor small custom history_step values (e.g. unit tests passing tiny steps).
    if h_step < 1024:
        return _align_up(need, h_step)
    for edge in _COARSE_CAPACITY_BUCKETS:
        if edge > 4 * h_step:
            break
        aligned = _align_up(edge, quantum)
        if need <= aligned:
            return aligned
    long_step = _align_up(max(h_step, 8192), quantum)
    return _align_up(need, long_step)


def history_rows(tokens: int) -> int:
    """The rows a draft history of ``tokens`` words takes on a pack of this family."""

    return _bucket_for_needed(max(1, int(tokens)), quantum=256, history_step=_history_step())


def _is_coarse_bucket(cap: int, *, quantum: int, history_step: int) -> bool:
    if cap <= 0 or cap % quantum != 0:
        return False
    return _bucket_for_needed(cap, quantum=quantum, history_step=history_step) == cap


def _choose_capacity(
    needed: int,
    current_cap: int,
    *,
    ratio: int,
    kv_step: int,
    history_step: int,
) -> int:
    """Choose a coarse, monotonically bucketed QSA buffer capacity.

    Avoids accepting arbitrary modulo-4 / modulo-256 capacities verbatim, which
    previously exploded ``ReplaySite`` geometry keys past the 96-program LRU
    cap (174 built / 80 evicted). Buffers already sitting on a valid coarse
    bucket >= ``needed`` are kept in place with zero reallocation.
    """

    quantum = math.lcm(max(1, int(ratio)), max(1, int(kv_step)))
    need = max(1, int(needed))
    cur = int(current_cap)
    if cur >= need and _is_coarse_bucket(cur, quantum=quantum, history_step=history_step):
        return cur
    return _bucket_for_needed(need, quantum=quantum, history_step=history_step)


def prepare_qsa_layer_buffers(
    entry: Any,
    layer: Any,
    *,
    rows_needed: int,
    dtype: mx.Dtype,
) -> tuple[int, int, int, bool]:
    """Normalize one ``QSACache`` entry to fixed-capacity ``(cap, cap, cap, cap//ratio)``.

    Returns ``(offset, cap, ratio, modified)``. Steady-state calls where all
    four buffers already match ``cap`` perform zero allocations and zero evals.
    """

    attn = layer.self_attn
    indexer = attn.indexer
    ratio = max(1, int(getattr(entry, "ratio", getattr(indexer, "ratio", 4)) or 4))
    kv_step = max(1, int(getattr(entry.kv, "step", 256) or 256))
    offset = int(entry.kv.offset)
    needed = offset + int(rows_needed)

    k_buf = entry.kv.keys
    v_buf = entry.kv.values
    raw_buf = entry.raw_keys
    pooled_buf = entry.pooled

    cur_cap = 0
    if k_buf is not None and v_buf is not None and int(k_buf.shape[2]) == int(v_buf.shape[2]):
        cur_cap = int(k_buf.shape[2])
    cap = _choose_capacity(
        needed,
        cur_cap,
        ratio=ratio,
        kv_step=kv_step,
        history_step=_history_step(),
    )
    pooled_cap = cap // ratio

    if (
        k_buf is not None
        and v_buf is not None
        and raw_buf is not None
        and pooled_buf is not None
        and int(k_buf.shape[2]) == cap
        and int(v_buf.shape[2]) == cap
        and int(raw_buf.shape[1]) == cap
        and int(pooled_buf.shape[1]) == pooled_cap
    ):
        return offset, cap, ratio, False

    buf_dtype = k_buf.dtype if k_buf is not None else dtype
    idx_dtype = raw_buf.dtype if raw_buf is not None else buf_dtype

    if k_buf is None or v_buf is None:
        k_buf = mx.zeros((1, int(attn.n_kv_heads), cap, int(attn.head_dim)), dtype=buf_dtype)
        v_buf = mx.zeros((1, int(attn.n_kv_heads), cap, int(attn.head_dim)), dtype=buf_dtype)
    else:
        k_buf = _resize_axis(k_buf, cap, 2)
        v_buf = _resize_axis(v_buf, cap, 2)

    if raw_buf is None:
        raw_buf = mx.zeros((1, cap, int(indexer.head_dim)), dtype=idx_dtype)
    else:
        raw_buf = _resize_axis(raw_buf, cap, 1)

    if pooled_buf is None:
        pooled_buf = mx.zeros((1, pooled_cap, int(indexer.head_dim)), dtype=idx_dtype)
    else:
        pooled_buf = _resize_axis(pooled_buf, pooled_cap, 1)

    mx.eval(k_buf, v_buf, raw_buf, pooled_buf)
    entry.kv.keys = k_buf
    entry.kv.values = v_buf
    entry.raw_keys = raw_buf
    entry.pooled = pooled_buf
    entry.pooled_len = min(int(entry.pooled_len), offset // ratio)
    entry.pooled_f32_t = None
    return offset, cap, ratio, True


def resolve_rope_delta(
    layers: Sequence[Any],
    offset: int,
    ratio: int,
    explicit_delta: int | None,
) -> tuple[int | None, str | None]:
    """Resolve vision M-RoPE delta, declining cleanly if inside the prompt table."""

    if explicit_delta is not None:
        return int(explicit_delta), None
    vrope = vision_rope_state()
    if vrope is None:
        return None, None
    if not any(
        getattr(layer.self_attn, "_mrope_axes", None) is not None
        for layer in layers
    ):
        return None, None
    table, delta = vrope
    if table is not None and int(table.shape[1]) > 0:
        block_start = (int(offset) // max(1, int(ratio))) * max(1, int(ratio))
        if block_start < int(table.shape[1]):
            return None, "vision_mrope_table_overlap"
    return int(delta), None


def validate_mtp_layers(rt: Any) -> tuple[Any, Any, tuple[Any, ...], str]:
    """Validate that ``rt`` carries a QSA-backed ``Qwen4ExpMTP`` head."""

    text = extract_text_model(rt)
    mtp = getattr(text, "mtp", None)
    if text is None or mtp is None:
        return text, mtp, (), "no_qwen4_mtp"
    layers = tuple(getattr(mtp, "layers", ()))
    if not layers:
        return text, mtp, (), "no_mtp_layers"
    for layer in layers:
        if getattr(layer, "is_linear", False) or getattr(layer, "self_attn", None) is None:
            return text, mtp, (), "unsupported_mtp_layer"
        if getattr(layer.self_attn, "indexer", None) is None:
            return text, mtp, (), "no_qsa_indexer"
    return text, mtp, layers, ""


# ---------------------------------------------------------------------------
# 1-launch bit-exact K-norm + partial RoPE -> head-major Metal kernel
# ---------------------------------------------------------------------------

_K_NORM_ROPE_DTYPES = (mx.bfloat16, mx.float16, mx.float32)
_K_NORM_ROPE_HEAD_DIMS = (64, 128, 256)

_K_NORM_ROPE_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""


def _dtype_tag(dtype: mx.Dtype) -> str:
    return {
        mx.bfloat16: "bf16",
        mx.float16: "f16",
        mx.float32: "f32",
    }[dtype]


def _float_tag(value: float) -> str:
    return (
        format(float(value), ".9g")
        .replace("-", "m")
        .replace("+", "p")
        .replace(".", "d")
    )


@lru_cache(maxsize=256)
def _k_norm_partial_rope_kernel(
    rows: int,
    heads_k: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    attention_scaling: float,
    dtype: mx.Dtype,
):
    """Single-launch bit-exact ``k_norm`` + partial RoPE -> ``[1, Hkv, W, D]``.

    Matches MLX ``nn.RMSNorm`` (128-wide simdgroup chunk reduction) and stock
    ``_rope_cos_sin`` + ``_apply_partial_rope`` (distinct fp32 products without
    FMA contraction) bit-for-bit across all bf16/fp16/fp32 values, with zero
    separate transpose copy and zero ``q_proj`` work.
    """

    half_rot = rotary_dim // 2
    header = (
        _K_NORM_ROPE_HEADER
        + f"""
constant constexpr uint ROWS = {int(rows)}u;
constant constexpr uint HK = {int(heads_k)}u;
constant constexpr uint HEAD_DIM = {int(head_dim)}u;
constant constexpr uint ROTARY_DIM = {int(rotary_dim)}u;
constant constexpr uint HALF_ROTARY = {int(half_rot)}u;
constant constexpr float RMS_EPS = {repr(float(eps))}f;
constant constexpr float ROPE_ATTENTION_SCALE = {repr(float(attention_scaling))}f;
"""
    )
    source = """
        const uint slot = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        if (slot >= ROWS * HK) {
            return;
        }
        const uint row = slot / HK;
        const uint kh = slot - row * HK;

        const device T* src = k
            + (size_t)row * (size_t)k_strides[1]
            + (size_t)kh * (size_t)k_strides[2];
        const size_t d_stride = (size_t)k_strides[3];
        const size_t nw_stride = (size_t)k_nw_strides[0];
        device T* dst = k_out + ((size_t)kh * ROWS + row) * HEAD_DIM;

        float square_sum = 0.0f;
        for (uint chunk = 0u; chunk < HEAD_DIM; chunk += 128u) {
            float acc = 0.0f;
            const uint lane_base = chunk + lane * 4u;
            if (d_stride == 1u) {
                for (uint i = 0u; i < 4u; ++i) {
                    const uint dim = lane_base + i;
                    if (dim < HEAD_DIM) {
                        const float v = float(src[dim]);
                        acc += v * v;
                    }
                }
            } else {
                for (uint i = 0u; i < 4u; ++i) {
                    const uint dim = lane_base + i;
                    if (dim < HEAD_DIM) {
                        const float v = float(src[(size_t)dim * d_stride]);
                        acc += v * v;
                    }
                }
            }
            square_sum += simd_sum(acc);
        }
        const float inv_rms = metal::precise::rsqrt(square_sum / float(HEAD_DIM) + RMS_EPS);
        const float position = float(pos_start[0] + (int)row);

        for (uint pair = lane; pair < HALF_ROTARY; pair += 32u) {
            const T first_norm =
                k_nw[(size_t)pair * nw_stride] *
                static_cast<T>(float(src[(size_t)pair * d_stride]) * inv_rms);
            const T second_norm =
                k_nw[(size_t)(pair + HALF_ROTARY) * nw_stride] *
                static_cast<T>(float(src[(size_t)(pair + HALF_ROTARY) * d_stride]) * inv_rms);

            const float theta =
                position * float(inv_freq[(size_t)pair * inv_freq_strides[0]]);
            const float cosine = metal::precise::cos(theta) * ROPE_ATTENTION_SCALE;
            const float sine = metal::precise::sin(theta) * ROPE_ATTENTION_SCALE;

            // Distinct fp32 products prevent FMA contraction drift on bf16/f16 cutoffs.
            const float first = float(first_norm);
            const float second = float(second_norm);
            const float fc = first * cosine;
            const float ss = second * sine;
            const float sc = second * cosine;
            const float fs = first * sine;
            dst[pair] = static_cast<T>(fc - ss);
            dst[pair + HALF_ROTARY] = static_cast<T>(sc + fs);
        }

        for (uint dim = ROTARY_DIM + lane; dim < HEAD_DIM; dim += 32u) {
            dst[dim] =
                k_nw[(size_t)dim * nw_stride] *
                static_cast<T>(float(src[(size_t)dim * d_stride]) * inv_rms);
        }
    """
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qwen4_mtp_adv_knorm_rope_r{rows}_hk{heads_k}_"
            f"d{head_dim}_rot{rotary_dim}_s{_float_tag(attention_scaling)}_{_dtype_tag(dtype)}"
        ),
        input_names=["k", "k_nw", "inv_freq", "pos_start"],
        output_names=["k_out"],
        header=header,
        source=source,
        ensure_row_contiguous=False,
    )


def fused_k_norm_partial_rope_head_major(
    k: mx.array,
    k_norm: Any,
    inv_freq: mx.array,
    *,
    rope_start: int | mx.array,
    attention_scaling: float = 1.0,
) -> mx.array:
    """Compute ``k_norm(k)`` + partial RoPE + ``transpose(0, 2, 1, 3)`` bit-exactly.

    Uses the 1-launch Metal kernel on GPU for supported dtypes/head dims and
    falls back cleanly to pure MLX otherwise.
    """

    rows = int(k.shape[1])
    heads_k = int(k.shape[2])
    head_dim = int(k.shape[3])
    rotary_dim = 2 * int(inv_freq.shape[0])
    nw = k_norm.weight
    eps = float(getattr(k_norm, "eps", 1e-6))

    if (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and int(k.shape[0]) == 1
        and k.dtype in _K_NORM_ROPE_DTYPES
        and nw.dtype == k.dtype
        and head_dim in _K_NORM_ROPE_HEAD_DIMS
        and 0 <= rotary_dim <= head_dim
        and rotary_dim % 2 == 0
    ):
        pos_arr = (
            rope_start.reshape((1,)).astype(mx.int32)
            if isinstance(rope_start, mx.array)
            else mx.array([int(rope_start)], dtype=mx.int32)
        )
        kernel = _k_norm_partial_rope_kernel(
            rows=rows,
            heads_k=heads_k,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            eps=eps,
            attention_scaling=float(attention_scaling),
            dtype=k.dtype,
        )
        (k_out,) = kernel(
            inputs=[k, nw, inv_freq, pos_arr],
            template=[("T", k.dtype)],
            grid=(rows * heads_k * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(1, heads_k, rows, head_dim)],
            output_dtypes=[k.dtype],
        )
        return k_out

    from .models.qwen4_exp import _apply_partial_rope, _rope_cos_sin

    k = k_norm(k)
    positions = rope_start + mx.arange(rows, dtype=mx.int32)
    cos, sin = _rope_cos_sin(positions, inv_freq, float(attention_scaling))
    k = _apply_partial_rope(k, cos, sin)
    return k.transpose(0, 2, 1, 3)


# ---------------------------------------------------------------------------
# Cache-only MTP history advance body (used by BOTH draft-fused and standalone)
# ---------------------------------------------------------------------------


def advance_mtp_layers_cache_only(
    text: Any,
    mtp: Any,
    layers: Sequence[Any],
    adv_hidden: mx.array,
    adv_tokens: mx.array,
    layer_caches: Sequence[TensorOffsetQSACache],
) -> mx.array:
    """Advance ``layer_caches`` by ``W`` committed verified rows (cache-only last layer).

    Executes inside a ``compiled_step_body()`` trace. Layers ``0..L-2`` run
    full ``DecoderLayer`` (their outputs feed layer ``li + 1``); the final
    layer ``L-1`` (the only layer on ``Qwen4-35B-A3B`` and ``Qwen3.8-Flash-Next``)
    writes only ``QSACache`` (``raw_keys``, ``pooled``, ``kv.keys``,
    ``kv.values``) and skips indexer Q/scoring/selection, SDPA, ``o_proj``,
    ``mlp_hyper_connection``, and MoE/MLP.

    Returns the updated ``next_offset`` scalar int32 array (``offset + W``).
    """

    from .models.qwen4_exp import _linear

    tok_emb = text.model.embed_tokens(adv_tokens)
    h = mtp._prepare_inputs_eager(adv_hidden, tok_emb)

    num_layers = len(layers)
    for li in range(num_layers - 1):
        h = layers[li](h, input_ids=None, ssm_mask=None, cache=layer_caches[li])

    last_layer = layers[-1]
    qsa = layer_caches[-1]
    if (
        "ple" in last_layer
        or getattr(last_layer, "is_linear", False)
        or getattr(last_layer, "self_attn", None) is None
        or getattr(last_layer.self_attn, "indexer", None) is None
    ):
        last_layer(h, input_ids=None, ssm_mask=None, cache=qsa)
        return layer_caches[0].kv.cache[2]

    mixed, _hyper, _inject = last_layer.attn_hyper_connection(h)
    attn = last_layer.self_attn
    indexer = attn.indexer
    B, S, _ = mixed.shape

    fused = getattr(attn, "qkv_fused", None)
    if fused is not None:
        outs = fused(mixed)
        if len(outs) == 4:
            _q, k, v, qk_idx = outs
        else:
            _q, k, v = outs
            qk_idx = indexer.index_qk_proj(mixed)
    else:
        k = _linear(attn.k_proj, mixed)
        v = _linear(attn.v_proj, mixed)
        qk_idx = indexer.index_qk_proj(mixed)

    _, k_idx = mx.split(qk_idx, [indexer.n_heads * indexer.head_dim], axis=-1)
    k_idx = k_idx.reshape(B, S, indexer.head_dim)

    pos_start = qsa.offset
    rope_start = qsa.rope_offset
    qsa.write_raw(k_idx)
    qsa._last_write_rows = int(S)
    indexer._extend_pooled(qsa, pos_start + S)

    k = k.reshape(B, S, attn.n_kv_heads, attn.head_dim)
    v = v.reshape(B, S, attn.n_kv_heads, attn.head_dim)
    k = fused_k_norm_partial_rope_head_major(
        k,
        attn.k_norm,
        attn._inv_freq,
        rope_start=rope_start,
        attention_scaling=float(attn._rope_attention_scaling),
    )
    v = v.transpose(0, 2, 1, 3)
    qsa.kv.update_and_fetch(k, v)
    return layer_caches[0].kv.cache[2]


def build_compiled_advance_fn(
    text: Any,
    mtp: Any,
    layers: Sequence[Any],
    *,
    caps: tuple[int, ...],
    ratios: tuple[int, ...],
    kv_steps: tuple[int, ...],
    budgets: tuple[int, ...],
    has_rope_delta: bool,
) -> Callable[..., tuple[mx.array, ...]]:
    """Compile a fixed-shape cache-only MTP advance function returning ``(next_offset, *caches)``."""

    from .models.qwen4_exp import _qsa_stock_rows_gather_kv

    num_layers = len(layers)

    def _advance_body(*args: mx.array):
        with compiled_step_body():
            adv_hidden = args[0]
            adv_tokens = args[1]
            offset = args[2]
            layer_caches: list[TensorOffsetQSACache] = []
            arg_idx = 3
            for li in range(num_layers):
                k_buf = args[arg_idx]
                v_buf = args[arg_idx + 1]
                raw_buf = args[arg_idx + 2]
                pooled_buf = args[arg_idx + 3]
                arg_idx += 4
                kv = TensorOffsetKVCache(k_buf, v_buf, offset, step=kv_steps[li])
                kv._granted = True
                qsa = TensorOffsetQSACache(
                    kv,
                    raw_buf,
                    pooled_buf,
                    compress_ratio=ratios[li],
                    rows_gather=False,
                    rows_gather_kv_m4=_qsa_stock_rows_gather_kv,
                    dense_capacity=caps[li],
                    indexer_budget=budgets[li],
                )
                layer_caches.append(qsa)

            rope_delta_arr = args[arg_idx] if has_rope_delta else None
            if rope_delta_arr is not None:
                for qsa in layer_caches:
                    qsa.rope_delta = rope_delta_arr

            next_offset = advance_mtp_layers_cache_only(
                text,
                mtp,
                layers,
                adv_hidden,
                adv_tokens,
                layer_caches,
            )
            cache_outs: list[mx.array] = []
            for qsa in layer_caches:
                cache_outs.extend(
                    (qsa.kv.cache[0], qsa.kv.cache[1], qsa.raw_keys, qsa.pooled)
                )
            return (next_offset, *cache_outs)

    return mx.compile(_advance_body)


# ---------------------------------------------------------------------------
# Fast zero-dispatch QSA rewind & deferred reconcile staging for generation.py
# ---------------------------------------------------------------------------


def rewind_qsa_mtp_cache(
    mtp_cache: Sequence[Any] | None,
    target_offset: int,
) -> bool:
    """Rewind ``QSACache`` logical offsets to ``target_offset`` with zero GPU work.

    Avoids ``QSACache.trim``'s per-round tail-zeroing slice updates whenever no
    speculative tree bookmark (``_spec_stack``) and no 3-axis M-RoPE position
    table (``position_ids``) are active. Every subsequent write overwrites the
    reclaimed slots before any pooled block or attention query can read them,
    and ``QSACache.state`` slices strictly to ``:offset`` / ``:pooled_len``.

    Falls back cleanly to ``entry.trim(...)`` for any cache that needs full
    bookmark/position restoration or is not a ``QSACache``.
    """

    if not mtp_cache:
        return True
    target = max(0, int(target_offset))
    all_fast = True
    for entry in mtp_cache:
        current = int(getattr(entry, "offset", 0))
        if current <= target:
            continue
        if (
            hasattr(entry, "kv")
            and hasattr(entry, "raw_keys")
            and hasattr(entry, "pooled")
            and hasattr(entry, "ratio")
            and not getattr(entry, "_spec_stack", None)
            and getattr(entry, "position_ids", None) is None
        ):
            ratio = max(1, int(entry.ratio))
            prev_pooled = int(entry.pooled_len)
            new_pooled = min(prev_pooled, target // ratio)
            entry.kv.offset = target
            entry.pooled_len = new_pooled
            entry.pooled_f32_t = None
            if new_pooled < prev_pooled and hasattr(entry, "_invalidate_rot8_adapters"):
                entry._invalidate_rot8_adapters(from_block=new_pooled)
            _REPORT["fast_rewinds"] += 1
        elif hasattr(entry, "trim"):
            entry.trim(current - target)
            _REPORT["trim_rewinds"] += 1
            all_fast = False
        else:
            all_fast = False
    return all_fast


@dataclass
class PendingMtpAdvance:
    """Deferred committed MTP history rows waiting to fold into the next draft.

    When ``full_window`` is set, it holds a single contiguous ``[1, W + 1, C*H]``
    slice (typically ``verify_hidden[:, :W + 1, :]``) whose first ``W`` rows are
    ``hidden`` and whose final row ``W`` is the next round's draft hidden —
    allowing :meth:`Qwen4DraftProgram.run_chain` to consume both with zero
    copy, zero concat, and zero shared-buffer input aliasing.
    """

    hidden: mx.array
    tokens: tuple[int, ...]
    full_window: mx.array | None = None

    @property
    def rows(self) -> int:
        return len(self.tokens)


def plan_and_rewind_reconcile(
    mtp_cache: Sequence[Any],
    *,
    cycle_offset: int,
    committed_tokens: Sequence[int],
    primary_hidden: mx.array,
    authoritative_after_primary: mx.array,
    next_hidden_contiguous_source: mx.array | None = None,
) -> tuple[MTPIndexerReplayPlan, PendingMtpAdvance | None]:
    """Compute the exact reconcile plan, fast-rewind ``mtp_cache``, and stage pending rows.

    Replaces the eager ``_rollback_mtp_cache`` + ``append_mtp_history`` step at
    the end of verify with an O(1) host rewind plus a :class:`PendingMtpAdvance`
    payload (or ``None`` when ``W == 0``, i.e. 0 drafts accepted and primary
    was already staged during drafting).
    """

    if not committed_tokens:
        raise ValueError("committed MTP history cannot be empty")
    observed = int(getattr(mtp_cache[0], "offset", 0)) if mtp_cache else int(cycle_offset)
    plan = precompute_mtp_indexer_replay(
        cycle_offset=int(cycle_offset),
        observed_offset=observed,
    )
    rewind_qsa_mtp_cache(mtp_cache, plan.rollback_offset)
    history_tokens = tuple(int(t) for t in plan.reappend_tokens(committed_tokens))
    rows_needed = plan.authoritative_hidden_rows(len(committed_tokens))
    if not history_tokens:
        return plan, None

    full_window: mx.array | None = None
    if plan.primary_staged:
        history_hidden = authoritative_after_primary[:, :rows_needed, :]
        if (
            next_hidden_contiguous_source is not None
            and int(next_hidden_contiguous_source.shape[1]) >= rows_needed + 1
        ):
            full_window = next_hidden_contiguous_source[:, : rows_needed + 1, :]
    else:
        continuation_rows = max(0, rows_needed - 1)
        if continuation_rows:
            history_hidden = mx.concatenate(
                [
                    primary_hidden[:, :1, :],
                    authoritative_after_primary[:, :continuation_rows, :],
                ],
                axis=1,
            )
        else:
            history_hidden = primary_hidden[:, :1, :]

    if int(history_hidden.shape[1]) != len(history_tokens):
        raise RuntimeError(
            "MTP replay metadata/hidden rows disagree: "
            f"{len(history_tokens)} tokens vs {history_hidden.shape[1]} rows"
        )
    return plan, PendingMtpAdvance(
        hidden=history_hidden,
        tokens=history_tokens,
        full_window=full_window,
    )


# ---------------------------------------------------------------------------
# ReplaySite("qwen4.mtp_advance") & standalone Qwen4MtpAdvanceProgram
# ---------------------------------------------------------------------------


def _output_name(index: int) -> str:
    return f"qwen4_mtp_advance_out[{index}]"


def advance_site(rt: Any) -> ReplaySite:
    """Process-lifetime ``ReplaySite("qwen4.mtp_advance")`` attached to ``rt``."""

    site = getattr(rt, _SITE_ATTRIBUTE, None)
    if site is None:
        if native_enabled():
            load_early()
        try:
            ref = weakref.ref(rt)
            get_rt = ref
        except TypeError:
            def get_rt(_owner=rt):
                return _owner

        site = ReplaySite(
            ADVANCE_SITE,
            output_names=_output_name,
            split=0,
            settle_copies=True,
        )
        site.pin_from(lambda: collect_mtp_pins(get_rt(), include_lm_head=False))
        site.pin_before_each_recording(lambda: collect_mtp_live_pins(get_rt()))
        object.__setattr__(rt, _SITE_ATTRIBUTE, site)
        sites_qwen4._SITES.add(site)
    return site


@dataclass
class Qwen4MtpAdvanceResult:
    """Result of one :meth:`Qwen4MtpAdvanceProgram.advance` invocation."""

    rows: int
    new_offset: int
    native_used: bool


class Qwen4MtpAdvanceProgram:
    """Standalone compiled + native-replayed cache-only MTP history advance.

    Advances ``QSACache`` entries by ``W = 1..16`` committed verified rows in
    ONE ``ReplaySite("qwen4.mtp_advance")`` Metal command buffer with in-place
    bank aliasing and zero MoE/SDPA/indexer-scoring work on the final MTP layer.
    """

    def __init__(self, rt: Any) -> None:
        self.rt = rt
        self._text, self._mtp, self._layers, self._ineligible_reason = validate_mtp_layers(rt)
        self._compiled: OrderedDict[tuple[Any, ...], Callable[..., tuple[mx.array, ...]]] = OrderedDict()
        self._broken: str = ""
        if not self._ineligible_reason:
            if native_enabled():
                load_early()
            warm_mtp_lazy_kernels(self._mtp)
            materialize_mtp_params(self._text, self._mtp, include_lm_head=False)

    def _get_compiled(
        self,
        *,
        window: int,
        caps: tuple[int, ...],
        ratios: tuple[int, ...],
        kv_steps: tuple[int, ...],
        budgets: tuple[int, ...],
        has_rope_delta: bool,
        dtype: mx.Dtype,
    ) -> Callable[..., tuple[mx.array, ...]]:
        from .models.qwen4_exp import _qsa_dense_verify_fused_enabled

        qsa_fused = bool(_qsa_dense_verify_fused_enabled())
        key = (
            int(window),
            caps,
            ratios,
            kv_steps,
            budgets,
            bool(has_rope_delta),
            str(dtype),
            qsa_fused,
        )
        fn = self._compiled.get(key)
        if fn is not None:
            self._compiled.move_to_end(key)
            return fn
        fn = build_compiled_advance_fn(
            self._text,
            self._mtp,
            self._layers,
            caps=caps,
            ratios=ratios,
            kv_steps=kv_steps,
            budgets=budgets,
            has_rope_delta=has_rope_delta,
        )
        _lru_cache_put(self._compiled, key, fn)
        return fn

    def advance(
        self,
        hidden_states: mx.array,
        token_ids: Sequence[int] | np.ndarray | mx.array,
        mtp_cache: Sequence[Any],
        *,
        committed: int | None = None,
        rope_delta: int | None = None,
    ) -> Qwen4MtpAdvanceResult | None:
        """Advance ``mtp_cache`` by ``W`` committed verified rows (``1 <= W <= MAX_WINDOW``).

        Returns ``None`` on clean decline so callers can fall back to stock
        ``_append_mtp_history`` seamlessly.
        """

        if self._broken:
            return _decline(self._broken)
        if self._ineligible_reason:
            return _decline(self._ineligible_reason)
        if not mtp_cache or len(mtp_cache) != len(self._layers):
            return _decline("advance_layers")

        if isinstance(token_ids, mx.array):
            tok_arr = token_ids.reshape(1, -1).astype(mx.int32)
            window = int(tok_arr.shape[1])
        else:
            tok_list = [int(t) for t in token_ids]
            window = len(tok_list)
            if window == 0:
                cur_off = int(getattr(mtp_cache[0], "offset", 0))
                return Qwen4MtpAdvanceResult(rows=0, new_offset=cur_off, native_used=False)
            tok_arr = mx.array([tok_list], dtype=mx.int32)

        if window == 0:
            cur_off = int(getattr(mtp_cache[0], "offset", 0))
            return Qwen4MtpAdvanceResult(rows=0, new_offset=cur_off, native_used=False)
        if window > MAX_WINDOW:
            return _decline("window_too_large")
        if hidden_states.ndim != 3 or int(hidden_states.shape[0]) != 1 or int(hidden_states.shape[1]) != window:
            raise ValueError(
                f"hidden_states must have shape [1, {window}, C*H], got {tuple(hidden_states.shape)}"
            )

        offsets: list[int] = []
        caps: list[int] = []
        ratios: list[int] = []
        kv_steps: list[int] = []
        budgets: list[int] = []
        for entry, layer in zip(mtp_cache, self._layers):
            if not hasattr(entry, "kv") or not hasattr(entry, "raw_keys"):
                return _decline("not_qsa_cache")
            off, cap, ratio, _modified = prepare_qsa_layer_buffers(
                entry, layer, rows_needed=window, dtype=hidden_states.dtype
            )
            offsets.append(off)
            caps.append(cap)
            ratios.append(ratio)
            kv_steps.append(max(1, int(getattr(entry.kv, "step", 256) or 256)))
            idx = layer.self_attn.indexer
            budgets.append(int(idx.block_topk * idx.ratio))

        base_offset = offsets[0]
        if any(off != base_offset for off in offsets):
            return _decline("mismatched_layer_offsets")

        resolved_delta, delta_decline = resolve_rope_delta(
            self._layers, base_offset, ratios[0], rope_delta
        )
        if delta_decline is not None:
            return _decline(delta_decline)
        has_rope_delta = resolved_delta is not None

        offset_arr = mx.array(base_offset, dtype=mx.int32)
        adv_fn = self._get_compiled(
            window=window,
            caps=tuple(caps),
            ratios=tuple(ratios),
            kv_steps=tuple(kv_steps),
            budgets=tuple(budgets),
            has_rope_delta=has_rope_delta,
            dtype=hidden_states.dtype,
        )

        # Drop container refs so MLX and ReplaySite donate QSA cache banks in place.
        inputs: list[mx.array] = [hidden_states, tok_arr, offset_arr]
        for entry in mtp_cache:
            inputs.extend((entry.kv.keys, entry.kv.values, entry.raw_keys, entry.pooled))
            entry.kv.keys = None
            entry.kv.values = None
            entry.raw_keys = None
            entry.pooled = None
        if has_rope_delta:
            inputs.append(mx.array([int(resolved_delta)], dtype=mx.int32))

        num_layers = len(self._layers)
        windows: list[tuple[int, int, int, int, int]] = []
        for li in range(num_layers):
            in_base = 3 + 4 * li
            out_base = 4 * li
            windows.extend(
                (
                    (in_base, 2, 2, window, out_base),          # kv.keys [1, H_kv, cap, D]
                    (in_base + 1, 2, 2, window, out_base + 1),  # kv.values [1, H_kv, cap, D]
                    (in_base + 2, 1, 2, window, out_base + 2),  # raw_keys [1, cap, D_idx]
                )
            )

        from .models.qwen4_exp import _qsa_dense_verify_fused_enabled

        family = (
            "qwen4_mtp_advance",
            int(window),
            num_layers,
            str(hidden_states.dtype),
            has_rope_delta,
            bool(_qsa_dense_verify_fused_enabled()),
        )
        geometry = (*family, tuple(caps))

        ticket = None
        if native_enabled():
            site = advance_site(self.rt)
            quiet = False if committed is None else site.quiet_start(int(committed), family)
            if site.plan(geometry, quiet=quiet, family=family):
                ticket = site.begin(
                    geometry,
                    inputs,
                    extra_refs=1,
                    quiet=quiet,
                    planned=True,
                    windows=windows,
                    kin=family,
                )

        native_used = bool(ticket is not None and ticket.native)
        if native_used:
            outputs = list(ticket.outputs)
            inputs.clear()
        else:
            adv_args = list(inputs)
            inputs.clear()
            try:
                raw_out = adv_fn(*adv_args)
                adv_args.clear()
                outputs = list(raw_out[1:])
                raw_out = None
            except Exception as exc:  # noqa: BLE001 - restore caches and fall back cleanly
                if len(adv_args) >= 3 + 4 * num_layers:
                    for li, entry in enumerate(mtp_cache):
                        base = 3 + 4 * li
                        entry.kv.keys = adv_args[base]
                        entry.kv.values = adv_args[base + 1]
                        entry.raw_keys = adv_args[base + 2]
                        entry.pooled = adv_args[base + 3]
                if ticket is not None:
                    ticket.abandon("trace_failed", repr(exc)[:200])
                self._broken = f"trace_failed:{type(exc).__name__}"
                print(
                    f"[mtplx] qwen4 mtp advance program off for this process: {exc!r}"[:300],
                    flush=True,
                )
                return _decline(self._broken)

        if ticket is not None:
            ticket.finish(outputs)
        if not native_used and (ticket is None or ticket.kind == "fallback"):
            mx.eval(*outputs)

        new_offset = base_offset + window
        for li, entry in enumerate(mtp_cache):
            out_base = 4 * li
            entry.kv.keys = outputs[out_base]
            entry.kv.values = outputs[out_base + 1]
            entry.raw_keys = outputs[out_base + 2]
            entry.pooled = outputs[out_base + 3]
            entry.kv.offset = new_offset
            entry.pooled_len = new_offset // ratios[li]
            entry.pooled_f32_t = None

        _REPORT["advances"] += 1
        _REPORT["rows"] += window
        _REPORT["windows"][window] = _REPORT["windows"].get(window, 0) + 1
        if native_used:
            _REPORT["native_advances"] += 1
        else:
            _REPORT["compiled_advances"] += 1
        return Qwen4MtpAdvanceResult(
            rows=window,
            new_offset=new_offset,
            native_used=native_used,
        )


def for_runtime(
    rt: Any,
    *,
    why_not: dict[str, Any] | None = None,
) -> Qwen4MtpAdvanceProgram | None:
    """Return a cached ``Qwen4MtpAdvanceProgram`` for ``rt``, or ``None`` if declined."""

    def refuse(reason: str) -> None:
        if why_not is not None:
            why_not["reason"] = reason
        _decline(reason)
        return None

    if not enabled():
        return refuse("switched_off")
    cached = getattr(rt, "_mtplx_qwen4_mtp_advance_program", None)
    if cached is None:
        program = Qwen4MtpAdvanceProgram(rt)
        if program._ineligible_reason:
            return refuse(program._ineligible_reason)
        object.__setattr__(rt, "_mtplx_qwen4_mtp_advance_program", program)
        cached = program
    if why_not is not None:
        why_not["reason"] = "admitted"
    return cached


def clear_runtime_caches(rt: Any | None) -> int:
    """Drop cached ``Qwen4MtpAdvanceProgram`` attached to ``rt`` (#546)."""
    if rt is None:
        return 0
    cached = getattr(rt, "_mtplx_qwen4_mtp_advance_program", None)
    if cached is None:
        return 0
    object.__setattr__(rt, "_mtplx_qwen4_mtp_advance_program", None)
    return 1


__all__ = [
    "ADVANCE_SITE",
    "HISTORY_STEP",
    "MAX_WINDOW",
    "NATIVE_SWITCH",
    "PendingMtpAdvance",
    "Qwen4MtpAdvanceProgram",
    "Qwen4MtpAdvanceResult",
    "SWITCH",
    "advance_mtp_layers_cache_only",
    "advance_site",
    "build_compiled_advance_fn",
    "collect_arrays",
    "collect_mtp_live_pins",
    "collect_mtp_pins",
    "enabled",
    "extract_text_model",
    "for_runtime",
    "fused_k_norm_partial_rope_head_major",
    "materialize_mtp_params",
    "native_enabled",
    "plan_and_rewind_reconcile",
    "prepare_qsa_layer_buffers",
    "report",
    "reset_report",
    "resolve_rope_delta",
    "rewind_qsa_mtp_cache",
    "validate_mtp_layers",
    "warm_mtp_lazy_kernels",
]
