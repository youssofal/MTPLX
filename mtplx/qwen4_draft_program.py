# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native C++ ReplaySite multi-step MTP drafting for Qwen4-Exp / Qwen4-35B-A3B.

On Qwen4 trunks (``model_type`` in ``qwen4_exp``, ``qwen4``, ``qwen4_moe``),
each eager MTP draft step builds ~45 MLX ops in Python (embedding lookup,
``pre_fc_norm_hidden`` / ``fc_hidden`` / ``pre_fc_norm_embedding`` /
``fc_embedding``, ``attn_hyper_connection``, QSA indexer + attention,
``mlp_hyper_connection``, MoE/MLP block, ``hyper_connection_mixer``,
FR-Spec 65K or full ``lm_head``, and top-k/argmax selection).

This module lowers both single-step (``D=1``) and multi-step chained
(``D=1, 2, 3, ...``) Qwen4 MTP drafting into a fixed-shape ``mx.compile``
program backed by ``graphbank.TensorOffsetQSACache`` and replayed in a single
Metal command buffer by ``ReplaySite("qwen4.draft")``:

* **Greedy (``temperature <= 0``):** unrolls ``D`` MTP steps on GPU using
  ``mx.argmax`` on the compact FR-Spec 65K row (mapped through the strictly
  ascending ranked table) or on the full ``lm_head`` when FR-Spec is absent,
  feeding ``next_token`` and ``next_widened`` directly between steps with zero
  Python and zero host synchronization between steps.
* **Sampled (``temperature > 0, top_k > 0``):** accepts ``uniforms [D]``
  (float32) drawn on the host from the request RNG. Each step runs
  ``Qwen4ExpMTP.fuse_and_run`` -> ``hyper_connection_mixer`` -> compact FR-Spec
  (or full) projection -> :func:`mtplx.kernels.metal_topk_logprobs.fused_topk_logprobs_with_logits`
  (2 Metal dispatches) -> 1-launch Metal device inverse-CDF pick, feeding the
  predicted token and ``next_widened`` directly into step ``d + 1`` in ONE
  native command buffer. The host then re-verifies every step in float64 using
  :func:`mtplx.qwen4_draft_device_chain.host_distribution` and
  :func:`mtplx.qwen4_draft_device_chain.host_pick`, cutting and trimming the
  QSA cache on any float32/float64 CDF boundary disagreement (exact Class-B
  draft contract, zero target-distribution drift).
* **Single-step raw logits (``step_logits``):** runs one ``D=1`` step inside
  ``ReplaySite("qwen4.draft")`` and returns ``(logits, next_widened, native_used)``
  while updating the QSA cache in place.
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
from .kernels import metal_topk_logprobs
from . import qwen4_draft_device_chain as _device_chain
from .qwen4_mtp_advance import (
    MAX_WINDOW as MAX_ADVANCE_ROWS,
    build_compiled_advance_fn,
)
from .sampling import SamplerConfig, SparseDistribution

SWITCH = "MTPLX_QWEN4_DRAFT_PROGRAM"
NATIVE_SWITCH = "MTPLX_QWEN4_DRAFT_PROGRAM_NATIVE"
DRAFT_SITE = "qwen4.draft"
HISTORY_STEP = 4096

_SITE_ATTRIBUTE = "_mtplx_qwen4_native_draft_site"
_EXTRA_PINS_ATTRIBUTE = "_mtplx_qwen4_draft_extra_pins"

_TRUTHY = frozenset({"1", "on", "true", "yes"})
_FALSY = frozenset({"0", "off", "false", "no"})

_REPORT: dict[str, Any] = {
    "chains": 0,
    "steps": 0,
    "native_chains": 0,
    "compiled_chains": 0,
    "cuts": 0,
    "fused_advances": 0,
    "advance_rows": 0,
    "declined": {},
    "modes": {"greedy": 0, "sampled": 0, "logits": 0},
    "depths": {},
}


def enabled() -> bool:
    """True when ``MTPLX_QWEN4_DRAFT_PROGRAM`` is explicitly switched on."""

    return os.environ.get(SWITCH, "").strip().lower() in _TRUTHY


def native_enabled() -> bool:
    """True when native ``ReplaySite`` execution is allowed (default True; ``=0`` disables)."""

    raw = os.environ.get(NATIVE_SWITCH, "").strip().lower()
    if not raw:
        return True
    return raw not in _FALSY


def report() -> dict[str, Any]:
    """Process-wide counters for ``Qwen4DraftProgram``."""

    return {
        "chains": int(_REPORT["chains"]),
        "steps": int(_REPORT["steps"]),
        "native_chains": int(_REPORT["native_chains"]),
        "compiled_chains": int(_REPORT["compiled_chains"]),
        "cuts": int(_REPORT["cuts"]),
        "fused_advances": int(_REPORT["fused_advances"]),
        "advance_rows": int(_REPORT["advance_rows"]),
        "declined": dict(_REPORT["declined"]),
        "modes": dict(_REPORT["modes"]),
        "depths": dict(_REPORT["depths"]),
    }


def reset_report() -> None:
    """Reset process counters (tests and benchmarks)."""

    _REPORT["chains"] = 0
    _REPORT["steps"] = 0
    _REPORT["native_chains"] = 0
    _REPORT["compiled_chains"] = 0
    _REPORT["cuts"] = 0
    _REPORT["fused_advances"] = 0
    _REPORT["advance_rows"] = 0
    _REPORT["declined"].clear()
    _REPORT["modes"] = {"greedy": 0, "sampled": 0, "logits": 0}
    _REPORT["depths"].clear()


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
# Weight & operand pinning for ReplaySite("qwen4.draft")
# ---------------------------------------------------------------------------


def _extract_text_model(rt: Any) -> Any:
    model = getattr(rt, "model", None)
    if model is None:
        return None
    return getattr(model, "language_model", model)


def _collect_arrays(obj: Any, seen: set[int], out: list[mx.array]) -> None:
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
            _collect_arrays(item, seen, out)
        return
    if isinstance(obj, dict):
        for value in obj.values():
            _collect_arrays(value, seen, out)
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
                "_q4_verify_pack",
                "_v3_pack",
                "_mtplx_hc_mixer_row",
                "_inv_freq",
                "_mrope_axes",
                "_ids",
            ):
                _collect_arrays(getattr(sub, attr, None), seen, out)
            inner_head = getattr(sub, "head", None)
            if inner_head is not None and inner_head is not sub:
                _collect_arrays(inner_head, seen, out)
    else:
        for attr in (
            "_q8_verify_pack",
            "_q4_verify_pack",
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
                _collect_arrays(val, seen, out)


def _pins(rt: Any) -> list[mx.array]:
    """Every read-only array bound by Qwen4 MTP draft steps so zero weights copy as constants."""

    if rt is None:
        return []
    arrays: list[mx.array] = []
    seen: set[int] = set()
    for arr in sites_qwen4.model_arrays(rt):
        if isinstance(arr, mx.array) and id(arr) not in seen:
            seen.add(id(arr))
            arrays.append(arr)
    text = _extract_text_model(rt)
    if text is not None:
        _collect_arrays(text, seen, arrays)
        mtp = getattr(text, "mtp", None)
        mtp_start = len(arrays)
        _collect_arrays(mtp, seen, arrays)
        if mtp is not None and hasattr(mtp, "parameters"):
            from mlx.utils import tree_flatten

            mtp_params = [
                v for _k, v in tree_flatten(mtp.parameters()) if isinstance(v, mx.array)
            ]
            if mtp_params:
                # Materialize lazy sanitized packs (e.g. fused gate+up concat) before
                # pinning so recording never evaluates a popped pre-fusion weight.
                mx.eval(*mtp_params)
            for v in mtp_params:
                if id(v) not in seen:
                    seen.add(id(v))
                    arrays.append(v)
        if len(arrays) > mtp_start:
            mx.eval(*arrays[mtp_start:])
        inner_model = getattr(text, "model", None)
        if inner_model is not None:
            _collect_arrays(getattr(inner_model, "embed_tokens", None), seen, arrays)
        for attr in (
            "_mtplx_frspec_draft_head",
            "_mtplx_frspec_ids",
            "_mtplx_draft_lm_head",
            "_mtplx_frspec_saved_head",
            "lm_head",
        ):
            _collect_arrays(getattr(text, attr, None), seen, arrays)
    extra = getattr(rt, _EXTRA_PINS_ATTRIBUTE, None)
    if extra is not None:
        _collect_arrays(extra, seen, arrays)
    return arrays


def _live_pins(rt: Any) -> list[mx.array]:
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
        text = _extract_text_model(rt)
        mtp = getattr(text, "mtp", None) if text is not None else None
        if mtp is not None and hasattr(mtp, "named_modules"):
            for _mname, sub in mtp.named_modules():
                for attr in (
                    "_v3_pack",
                    "_q8_verify_pack",
                    "_q4_verify_pack",
                    "_mtplx_hc_mixer_row",
                    "_inv_freq",
                    "_mrope_axes",
                ):
                    _collect_arrays(getattr(sub, attr, None), seen, arrays)
        extra = getattr(rt, _EXTRA_PINS_ATTRIBUTE, None)
        if extra is not None:
            _collect_arrays(extra, seen, arrays)
    return arrays


def _register_extra_pins(rt: Any, arrays: Sequence[mx.array]) -> None:
    if not arrays:
        return
    bucket = getattr(rt, _EXTRA_PINS_ATTRIBUTE, None)
    if bucket is None:
        bucket = []
        object.__setattr__(rt, _EXTRA_PINS_ATTRIBUTE, bucket)
    seen = {id(a) for a in bucket}
    for arr in arrays:
        if isinstance(arr, mx.array) and id(arr) not in seen:
            seen.add(id(arr))
            bucket.append(arr)


def _output_name(index: int) -> str:
    return f"qwen4_draft_out[{index}]"


def draft_site(rt: Any) -> ReplaySite:
    """Process-lifetime ``ReplaySite("qwen4.draft")`` attached to ``rt``."""

    site = getattr(rt, _SITE_ATTRIBUTE, None)
    if site is None:
        if native_enabled():
            load_early()
        try:
            ref = weakref.ref(rt)
            get_rt = ref
        except TypeError:
            # Lightweight test doubles (e.g. SimpleNamespace) do not support weakrefs.
            def get_rt(_owner=rt):
                return _owner

        site = ReplaySite(
            DRAFT_SITE,
            output_names=_output_name,
            split=0,
            settle_copies=True,
            # 84 for the seven sizes up to 32,768 tokens (0 to 3 words accepted, 1 to 3 to draft), as many for chats
            # with a picture and for temperature 0. Each takes 0.3 MB, and only what somebody uses is made.
            program_limit=320,
        )
        site.pin_from(lambda: _pins(get_rt()))
        site.pin_before_each_recording(lambda: _live_pins(get_rt()))
        object.__setattr__(rt, _SITE_ATTRIBUTE, site)
        sites_qwen4._SITES.add(site)
    return site


# ---------------------------------------------------------------------------
# 1-launch Metal device inverse-CDF pick (supports compact FR-Spec & full vocab)
# ---------------------------------------------------------------------------

_PICK_HEADER_TEMPLATE = """
#include <metal_stdlib>
using namespace metal;
constant constexpr uint TOP = {k}u;
"""

_PICK_SOURCE_TEMPLATE = """
    uint ident[TOP];
    uint by_value[TOP];
    float mass[TOP];
    uint place[TOP];
    for (uint i = 0u; i < TOP; ++i) {{
        ident[i] = {ident_expr};
        by_value[i] = i;
        mass[i] = 0.0f;
        place[i] = ident[i];
    }}
    for (uint i = 0u; i < TOP; ++i) {{
        const float value = cand_vals[i];
        uint rank = 0u;
        for (uint j = 0u; j < TOP; ++j) {{
            const float other = cand_vals[j];
            rank += (other > value || (other == value && ident[j] < ident[i])) ? 1u : 0u;
        }}
        by_value[min(rank, TOP - 1u)] = i;
    }}
    float kept[TOP];
    float before = 0.0f;
    const float cut = top_p[0];
    for (uint r = 0u; r < TOP; ++r) {{
        const uint i = by_value[r];
        const float p = cand_probs[i];
        kept[i] = (before < cut) ? p : 0.0f;
        before += p;
    }}
    float total = 0.0f;
    for (uint i = 0u; i < TOP; ++i) {{
        uint rank = 0u;
        for (uint j = 0u; j < TOP; ++j) {{
            rank += (ident[j] < ident[i]) ? 1u : 0u;
        }}
        rank = min(rank, TOP - 1u);
        place[rank] = ident[i];
        mass[rank] = kept[i];
        total += kept[i];
    }}
    if (!(total > 0.0f)) {{
        token[0] = (int)ident[by_value[0]];
        return;
    }}
    uint pos_place[TOP];
    float pos_mass[TOP];
    uint n_pos = 0u;
    for (uint i = 0u; i < TOP; ++i) {{
        if (mass[i] > 0.0f) {{
            pos_place[n_pos] = place[i];
            pos_mass[n_pos] = mass[i];
            n_pos += 1u;
        }}
    }}
    if (n_pos == 0u) {{
        token[0] = (int)ident[by_value[0]];
        return;
    }}
    const float u = uniform[0];
    float running = 0.0f;
    uint pick = 0u;
    for (uint i = 0u; i < n_pos; ++i) {{
        running += pos_mass[i];
        if (running / total <= u) {{
            pick = i + 1u;
        }}
    }}
    pick = min(pick, n_pos - 1u);
    token[0] = (int)pos_place[pick];
"""

_PICK_SOURCE_WITH_IDS = _PICK_SOURCE_TEMPLATE.format(
    ident_expr="(uint)ids[(uint)cand_local[i]]"
)
_PICK_SOURCE_DIRECT = _PICK_SOURCE_TEMPLATE.format(
    ident_expr="(uint)cand_local[i]"
)


@lru_cache(maxsize=64)
def _pick_kernel(k: int, with_ids: bool):
    if with_ids:
        return mx.fast.metal_kernel(
            name=f"mtplx_qwen4_draft_pick_ids_k{k}",
            input_names=["cand_local", "cand_vals", "cand_probs", "ids", "uniform", "top_p"],
            output_names=["token"],
            header=_PICK_HEADER_TEMPLATE.format(k=int(k)),
            source=_PICK_SOURCE_WITH_IDS,
            ensure_row_contiguous=True,
        )
    return mx.fast.metal_kernel(
        name=f"mtplx_qwen4_draft_pick_direct_k{k}",
        input_names=["cand_local", "cand_vals", "cand_probs", "uniform", "top_p"],
        output_names=["token"],
        header=_PICK_HEADER_TEMPLATE.format(k=int(k)),
        source=_PICK_SOURCE_DIRECT,
        ensure_row_contiguous=True,
    )

_PICK_LOGPROBS_SOURCE_TEMPLATE = """
    uint ident[TOP];
    uint by_value[TOP];
    float probs_local[TOP];
    float mass[TOP];
    uint place[TOP];
    for (uint i = 0u; i < TOP; ++i) {{
        ident[i] = {ident_expr};
        const float p_val = metal::precise::exp(cand_logprobs[i]);
        probs_local[i] = p_val;
        cand_probs_out[i] = p_val;
        by_value[i] = i;
        mass[i] = 0.0f;
        place[i] = ident[i];
    }}
    for (uint i = 0u; i < TOP; ++i) {{
        const float value = cand_vals[i];
        uint rank = 0u;
        for (uint j = 0u; j < TOP; ++j) {{
            const float other = cand_vals[j];
            rank += (other > value || (other == value && ident[j] < ident[i])) ? 1u : 0u;
        }}
        by_value[min(rank, TOP - 1u)] = i;
    }}
    float kept[TOP];
    float before = 0.0f;
    const float cut = top_p[0];
    for (uint r = 0u; r < TOP; ++r) {{
        const uint i = by_value[r];
        const float p = probs_local[i];
        kept[i] = (before < cut) ? p : 0.0f;
        before += p;
    }}
    float total = 0.0f;
    for (uint i = 0u; i < TOP; ++i) {{
        uint rank = 0u;
        for (uint j = 0u; j < TOP; ++j) {{
            rank += (ident[j] < ident[i]) ? 1u : 0u;
        }}
        rank = min(rank, TOP - 1u);
        place[rank] = ident[i];
        mass[rank] = kept[i];
        total += kept[i];
    }}
    if (!(total > 0.0f)) {{
        token[0] = (int)ident[by_value[0]];
        return;
    }}
    uint pos_place[TOP];
    float pos_mass[TOP];
    uint n_pos = 0u;
    for (uint i = 0u; i < TOP; ++i) {{
        if (mass[i] > 0.0f) {{
            pos_place[n_pos] = place[i];
            pos_mass[n_pos] = mass[i];
            n_pos += 1u;
        }}
    }}
    if (n_pos == 0u) {{
        token[0] = (int)ident[by_value[0]];
        return;
    }}
    const float u = uniform[0];
    float running = 0.0f;
    uint pick = 0u;
    for (uint i = 0u; i < n_pos; ++i) {{
        running += pos_mass[i];
        if (running / total <= u) {{
            pick = i + 1u;
        }}
    }}
    pick = min(pick, n_pos - 1u);
    token[0] = (int)pos_place[pick];
"""

_PICK_LOGPROBS_SOURCE_WITH_IDS = _PICK_LOGPROBS_SOURCE_TEMPLATE.format(
    ident_expr="(uint)ids[(uint)cand_local[i]]"
)
_PICK_LOGPROBS_SOURCE_DIRECT = _PICK_LOGPROBS_SOURCE_TEMPLATE.format(
    ident_expr="(uint)cand_local[i]"
)


@lru_cache(maxsize=64)
def _pick_logprobs_kernel(k: int, with_ids: bool):
    if with_ids:
        return mx.fast.metal_kernel(
            name=f"mtplx_qwen4_draft_pick_lp_ids_k{k}",
            input_names=["cand_local", "cand_vals", "cand_logprobs", "ids", "uniform", "top_p"],
            output_names=["token", "cand_probs_out"],
            header=_PICK_HEADER_TEMPLATE.format(k=int(k)),
            source=_PICK_LOGPROBS_SOURCE_WITH_IDS,
            ensure_row_contiguous=True,
        )
    return mx.fast.metal_kernel(
        name=f"mtplx_qwen4_draft_pick_lp_direct_k{k}",
        input_names=["cand_local", "cand_vals", "cand_logprobs", "uniform", "top_p"],
        output_names=["token", "cand_probs_out"],
        header=_PICK_HEADER_TEMPLATE.format(k=int(k)),
        source=_PICK_LOGPROBS_SOURCE_DIRECT,
        ensure_row_contiguous=True,
    )



_ARGMAX_IDS_HEADER_TEMPLATE = """
#include <metal_stdlib>
using namespace metal;
static constant uint N_ROWS = {n}u;
"""

_ARGMAX_IDS_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    float best_val = -INFINITY;
    uint best_id = 0xFFFFFFFFu;
    bool has_val = false;
    for (uint i = tid; i < N_ROWS; i += 256u) {
        const float v = (float)logits[i];
        const uint id = (uint)ids[i];
        if (!isnan(v)) {
            if (!has_val || v > best_val || (v == best_val && id < best_id)) {
                best_val = v;
                best_id = id;
                has_val = true;
            }
        } else if (!has_val && id < best_id) {
            best_id = id;
        }
    }
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        const float ov = simd_shuffle_down(best_val, offset);
        const uint oid = simd_shuffle_down(best_id, offset);
        const uint ohas = simd_shuffle_down(has_val ? 1u : 0u, offset);
        if (ohas != 0u) {
            if (!has_val || ov > best_val || (ov == best_val && oid < best_id)) {
                best_val = ov;
                best_id = oid;
                has_val = true;
            }
        } else if (!has_val && oid < best_id) {
            best_id = oid;
        }
    }
    threadgroup float sg_val[8];
    threadgroup uint sg_id[8];
    threadgroup uint sg_has[8];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    if (lane == 0u) {
        sg_val[sg] = best_val;
        sg_id[sg] = best_id;
        sg_has[sg] = has_val ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sg_val[0];
        uint bid = sg_id[0];
        uint bhas = sg_has[0];
        for (uint s = 1u; s < 8u; ++s) {
            const float ov = sg_val[s];
            const uint oid = sg_id[s];
            const uint ohas = sg_has[s];
            if (ohas != 0u) {
                if (bhas == 0u || ov > bv || (ov == bv && oid < bid)) {
                    bv = ov;
                    bid = oid;
                    bhas = 1u;
                }
            } else if (bhas == 0u && oid < bid) {
                bid = oid;
            }
        }
        token[0] = (int)bid;
    }
"""


@lru_cache(maxsize=64)
def _argmax_ids_kernel(n_rows: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_qwen4_draft_argmax_ids_n{int(n_rows)}",
        input_names=["logits", "ids"],
        output_names=["token"],
        header=_ARGMAX_IDS_HEADER_TEMPLATE.format(n=int(n_rows)),
        source=_ARGMAX_IDS_SOURCE,
        ensure_row_contiguous=True,
    )


def _device_greedy_pick(
    row: mx.array,
    *,
    ids_mx: mx.array | None,
    ascending: bool,
) -> mx.array:
    """Exact greedy token id ``[1] int32`` breaking ties by smallest real token id."""

    row_1d = row.reshape(-1)
    if ids_mx is None:
        return mx.argmax(row_1d, axis=-1).astype(mx.int32).reshape(1)
    if ascending:
        local_id = mx.argmax(row_1d, axis=-1).astype(mx.int32)
        return mx.take(ids_mx, local_id).astype(mx.int32).reshape(1)
    n_rows = int(row_1d.shape[0])
    if mx.metal.is_available() and mx.default_device() == mx.gpu and n_rows > 0:
        (token,) = _argmax_ids_kernel(n_rows)(
            inputs=[row_1d, ids_mx],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[mx.int32],
        )
        return token
    max_val = mx.max(row_1d)
    sentinel = _int32_scalar_array(0x7FFFFFFF)
    ids_i32 = ids_mx.astype(mx.int32)
    return mx.min(mx.where(row_1d == max_val, ids_i32, sentinel)).reshape(1).astype(mx.int32)


@lru_cache(maxsize=64)
def _int32_scalar_array(value: int) -> mx.array:
    """Persistent int32 scalar array (stable buffer for ReplaySite)."""

    arr = mx.array(int(value), dtype=mx.int32)
    mx.eval(arr)
    return arr


@lru_cache(maxsize=128)
def _top_p_array(top_p: float) -> mx.array:
    """Persistent float32 [1] nucleus cutoff array (stable buffer for ReplaySite)."""

    nucleus = float(top_p) if 0.0 < float(top_p) < 1.0 else 2.0
    arr = mx.array([nucleus], dtype=mx.float32)
    mx.eval(arr)
    return arr


def _device_topk_support(
    row: mx.array,
    *,
    top_k: int,
    temperature: float,
) -> tuple[mx.array, mx.array, mx.array]:
    """Return ``(cand_local [k] int32, cand_vals [k] float32, cand_probs [k] float32)``."""

    row_1d = row.reshape(-1)
    k = int(top_k)
    temp = float(temperature)
    if metal_topk_logprobs.supported(row_1d, k):
        cand_local, cand_logprobs, cand_vals = (
            metal_topk_logprobs.fused_topk_logprobs_with_logits(
                row_1d,
                k,
                temperature=temp,
            )
        )
        cand_probs = mx.exp(cand_logprobs)
        return cand_local, cand_vals, cand_probs

    scaled = row_1d.astype(mx.float32) * (1.0 / temp)
    cand_local = mx.argpartition(-scaled, kth=k - 1, axis=-1)[:k].astype(mx.int32)
    cand_vals = mx.take(scaled, cand_local)
    log_total = mx.logsumexp(scaled, axis=-1, keepdims=True)
    cand_probs = mx.exp(cand_vals - log_total)
    return cand_local, cand_vals, cand_probs


def _device_inverse_cdf_pick(
    cand_local: mx.array,
    cand_vals: mx.array,
    cand_probs: mx.array,
    uniform_1d: mx.array,
    *,
    top_k: int,
    top_p: float,
    ids_mx: mx.array | None,
    ascending: bool,
) -> mx.array:
    """Device float32 prediction of ``host_pick`` returning ``[1] int32`` real token id."""

    k = int(top_k)
    if (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and 1 <= k <= 64
    ):
        top_p_arr = _top_p_array(top_p)
        u_arr = uniform_1d.astype(mx.float32).reshape(1)
        if ids_mx is not None:
            (token,) = _pick_kernel(k, True)(
                inputs=[cand_local, cand_vals, cand_probs, ids_mx, u_arr, top_p_arr],
                grid=(1, 1, 1),
                threadgroup=(1, 1, 1),
                output_shapes=[(1,)],
                output_dtypes=[mx.int32],
            )
            return token
        (token,) = _pick_kernel(k, False)(
            inputs=[cand_local, cand_vals, cand_probs, u_arr, top_p_arr],
            grid=(1, 1, 1),
            threadgroup=(1, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[mx.int32],
        )
        return token

    # Pure-MLX fallback (CPU or top_k > 64): mirrors qwen4_draft_device_chain.device_predict.
    order = mx.argsort(-cand_vals)
    probs_sorted = mx.take(cand_probs, order)
    local_sorted = mx.take(cand_local, order)
    if 0.0 < float(top_p) < 1.0:
        cumulative_before = mx.cumsum(probs_sorted) - probs_sorted
        probs_sorted = mx.where(cumulative_before < float(top_p), probs_sorted, 0.0)
    if ids_mx is not None and not ascending:
        sort_key = mx.take(ids_mx, local_sorted)
    else:
        sort_key = local_sorted
    by_id = mx.argsort(sort_key)
    local_by_id = mx.take(local_sorted, by_id)
    probs_by_id = mx.take(probs_sorted, by_id)
    cdf = mx.cumsum(probs_by_id)
    cdf = cdf / cdf[-1]
    # Count strictly-prefix buckets <= u instead of clamping mx.sum(cdf <= u)
    # with an inline scalar minimum: identical for every u (including ties,
    # u == 1.0, and NaNs) without emitting a scalar ss_Minimumint32 constant.
    if k <= 1:
        pick = _int32_scalar_array(0)
    else:
        pick = mx.sum(cdf[:-1] <= uniform_1d.reshape(())).astype(mx.int32)
    chosen_local = mx.take(local_by_id, pick)
    chosen = mx.take(ids_mx, chosen_local) if ids_mx is not None else chosen_local
    return chosen.reshape(1).astype(mx.int32)


# ---------------------------------------------------------------------------
# Draft head resolution (FR-Spec compact 65K vs full lm_head)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ResolvedHead:
    project: Callable[[mx.array], mx.array]
    ids_mx: mx.array | None
    ids_np: np.ndarray
    rows: int
    vocab_rows: int
    ascending: bool
    is_compact: bool
    identity_key: tuple[Any, ...]
    pin_arrays: tuple[mx.array, ...]


def _head_output_rows(head: Any, fallback: int) -> int:
    weight = getattr(head, "weight", None)
    if weight is not None and hasattr(weight, "shape") and len(weight.shape) >= 1:
        return int(weight.shape[0])
    inner = getattr(head, "head", None)
    if inner is not None:
        return _head_output_rows(inner, fallback)
    return int(fallback)


def _resolve_full_head_callable(text: Any) -> tuple[Callable[[mx.array], mx.array], Any]:
    saved = getattr(text, "_mtplx_frspec_saved_head", None)
    if saved is not None and callable(saved):
        return saved, saved
    configured = getattr(text, "_mtplx_draft_lm_head", None)
    if getattr(text, "_mtplx_uses_configured_draft_head", False) and callable(configured):
        return configured, configured
    args = getattr(text, "args", None)
    if args is not None and getattr(args, "tie_word_embeddings", False):
        emb = text.model.embed_tokens
        return emb.as_linear, emb
    lm_head = getattr(text, "lm_head", None)
    if lm_head is not None and callable(lm_head):
        return lm_head, lm_head
    hook = getattr(text, "_mtp_draft_head_logits", None)
    if callable(hook):
        return hook, getattr(hook, "__self__", None)
    raise ValueError("unable to resolve Qwen4 draft output head")


def _resolve_head(text: Any, chain_plan: Any | None) -> _ResolvedHead:
    vocab_fallback = int(getattr(getattr(text, "args", None), "vocab_size", 0) or 0)

    if chain_plan is not None:
        if chain_plan.head is not None:
            wrapper = chain_plan.head
            proj = getattr(wrapper, "head", wrapper)
            ids_mx = chain_plan.ids_mx
            if isinstance(ids_mx, mx.array):
                mx.eval(ids_mx)
            ids_np = np.asarray(chain_plan.ids_np, dtype=np.int64).reshape(-1)
            rows = int(chain_plan.rows)
            vocab_rows = int(chain_plan.vocab_rows)
            ascending = bool(chain_plan.ascending)
            pins: list[mx.array] = []
            seen: set[int] = set()
            _collect_arrays(proj, seen, pins)
            _collect_arrays(ids_mx, seen, pins)
            return _ResolvedHead(
                project=proj,
                ids_mx=ids_mx,
                ids_np=ids_np,
                rows=rows,
                vocab_rows=vocab_rows,
                ascending=ascending,
                is_compact=True,
                identity_key=("compact", rows, vocab_rows, id(proj), id(ids_mx)),
                pin_arrays=tuple(pins),
            )
        proj, owner = _resolve_full_head_callable(text)
        rows = int(chain_plan.rows)
        vocab_rows = int(chain_plan.vocab_rows)
        ids_np = np.asarray(chain_plan.ids_np, dtype=np.int64).reshape(-1)
        is_identity = (
            rows == vocab_rows
            and bool(chain_plan.ascending)
            and rows > 0
            and int(ids_np[0]) == 0
            and int(ids_np[-1]) == rows - 1
        )
        ids_mx = None if is_identity else chain_plan.ids_mx
        if isinstance(ids_mx, mx.array):
            mx.eval(ids_mx)
        pins = []
        seen = set()
        _collect_arrays(owner, seen, pins)
        _collect_arrays(ids_mx, seen, pins)
        return _ResolvedHead(
            project=proj,
            ids_mx=ids_mx,
            ids_np=ids_np,
            rows=rows,
            vocab_rows=vocab_rows,
            ascending=bool(chain_plan.ascending),
            is_compact=not is_identity,
            identity_key=("full", rows, vocab_rows, id(owner), id(ids_mx)),
            pin_arrays=tuple(pins),
        )

    # Auto-detect live FR-Spec compact head on text model.
    frspec = getattr(text, "_mtplx_frspec_draft_head", None)
    native_hook = getattr(text, "_mtp_draft_head_logits", None)
    configured = getattr(text, "_mtplx_draft_lm_head", None)
    frspec_live = (
        frspec is not None
        and (
            getattr(native_hook, "__self__", None) is frspec
            or configured is frspec
        )
        and hasattr(frspec, "head")
        and getattr(frspec, "_ids", None) is not None
    )
    if frspec_live:
        proj = frspec.head
        ids_mx = frspec._ids
        mx.eval(ids_mx)
        ids_np = getattr(frspec, "_host_ids", None)
        if ids_np is None:
            ids_np = np.asarray(ids_mx, dtype=np.int64).reshape(-1)
            ascending = bool(np.all(ids_np[1:] > ids_np[:-1]))
        else:
            ids_np = np.asarray(ids_np, dtype=np.int64).reshape(-1)
            ascending = bool(getattr(frspec, "_ascending_ids", np.all(ids_np[1:] > ids_np[:-1])))
        rows = int(ids_np.shape[0])
        vocab_rows = int(getattr(frspec, "_vocab_rows", vocab_fallback or rows))
        pins = []
        seen = set()
        _collect_arrays(proj, seen, pins)
        _collect_arrays(ids_mx, seen, pins)
        return _ResolvedHead(
            project=proj,
            ids_mx=ids_mx,
            ids_np=ids_np,
            rows=rows,
            vocab_rows=vocab_rows,
            ascending=ascending,
            is_compact=True,
            identity_key=("compact", rows, vocab_rows, id(proj), id(ids_mx)),
            pin_arrays=tuple(pins),
        )

    # Full vocabulary head (no FR-Spec).
    if getattr(text, "_mtplx_uses_configured_draft_head", False) and callable(configured):
        proj, owner = configured, configured
    elif callable(native_hook) and getattr(native_hook, "__self__", None) is not text:
        proj, owner = native_hook, getattr(native_hook, "__self__", None)
    else:
        proj, owner = _resolve_full_head_callable(text)
    rows = _head_output_rows(owner, vocab_fallback)
    vocab_rows = vocab_fallback or rows
    ids_np = np.arange(rows, dtype=np.int64)
    pins = []
    seen = set()
    _collect_arrays(owner, seen, pins)
    return _ResolvedHead(
        project=proj,
        ids_mx=None,
        ids_np=ids_np,
        rows=rows,
        vocab_rows=vocab_rows,
        ascending=True,
        is_compact=False,
        identity_key=("full", rows, vocab_rows, id(owner), 0),
        pin_arrays=tuple(pins),
    )


# ---------------------------------------------------------------------------
# QSA fixed-capacity buffer normalization
# ---------------------------------------------------------------------------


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


from .qwen4_mtp_advance import _choose_capacity, _lru_cache_put


def _prepare_qsa_layer_buffers(
    entry: Any,
    layer: Any,
    *,
    depth: int,
    dtype: mx.Dtype,
) -> tuple[int, int, int, bool]:
    """Normalize one ``QSACache`` entry to fixed-capacity ``(cap, cap, cap, cap//ratio)``.

    Returns ``(offset, cap, ratio, modified)``. Steady-state calls where all four
    buffers already match ``cap`` perform zero allocations and zero evaluations.
    """

    attn = layer.self_attn
    indexer = attn.indexer
    ratio = max(1, int(getattr(entry, "ratio", getattr(indexer, "ratio", 4)) or 4))
    kv_step = max(1, int(getattr(entry.kv, "step", 256) or 256))
    offset = int(entry.kv.offset)
    needed = offset + int(depth)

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


# ---------------------------------------------------------------------------
# Result container & Qwen4DraftProgram
# ---------------------------------------------------------------------------


@dataclass
class Qwen4DraftChainResult:
    """Result of one ``Qwen4DraftProgram.run_chain`` invocation."""

    tokens: list[int]
    distributions: list[SparseDistribution | None]
    hiddens: list[mx.array]
    predicted_ids: list[int]
    raw_support: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    cut_at: int | None
    native_used: bool
    advanced_rows: int = 0


class Qwen4DraftProgram:
    """Compiled + native-replayed multi-step Qwen4 MTP draft program.

    Executes ``D >= 1`` chained MTP draft steps inside ONE ``mx.compile`` graph
    and replays it via ``ReplaySite("qwen4.draft")`` in ONE Metal command buffer.
    """

    def __init__(
        self,
        rt: Any,
        *,
        depth: int = 1,
        sampler: SamplerConfig | None = None,
        chain_plan: Any | None = None,
    ) -> None:
        depth_i = int(depth)
        if depth_i < 1:
            raise ValueError(f"depth must be >= 1, got {depth!r}")
        self.rt = rt
        self.depth = depth_i
        self.sampler = sampler
        self.chain_plan = chain_plan
        self._text = _extract_text_model(rt)
        self._mtp = getattr(self._text, "mtp", None)
        self._ineligible_reason: str = ""

        if self._text is None or self._mtp is None:
            self._ineligible_reason = "no_qwen4_mtp"
            self._head: _ResolvedHead | None = None
            self._mode = "greedy"
            self._verify_plan = None
            self._compiled: dict[tuple[Any, ...], Callable[..., Any]] = {}
            self._compiled_adv: dict[tuple[Any, ...], Callable[..., tuple[mx.array, ...]]] = {}
            return

        layers = tuple(getattr(self._mtp, "layers", ()))
        if not layers:
            self._ineligible_reason = "no_mtp_layers"
            self._head = None
            self._mode = "greedy"
            self._verify_plan = None
            self._compiled = {}
            self._compiled_adv = {}
            return
        for layer in layers:
            if getattr(layer, "is_linear", False) or getattr(layer, "self_attn", None) is None:
                self._ineligible_reason = "unsupported_mtp_layer"
                self._head = None
                self._mode = "greedy"
                self._verify_plan = None
                self._compiled = {}
                self._compiled_adv = {}
                return
            if getattr(layer.self_attn, "indexer", None) is None:
                self._ineligible_reason = "no_qsa_indexer"
                self._head = None
                self._mode = "greedy"
                self._verify_plan = None
                self._compiled = {}
                self._compiled_adv = {}
                return

        self._layers = layers
        self._head = _resolve_head(self._text, chain_plan)

        if sampler is None or float(sampler.temperature) <= 0.0:
            self._mode = "greedy"
            self._temperature = 0.0
            self._top_k = 0
            self._top_p = 1.0
            self._verify_plan = None
        else:
            top_k = int(sampler.top_k)
            temp = float(sampler.temperature)
            top_p = float(sampler.top_p)
            if (
                float(getattr(sampler, "presence_penalty", 0.0)) != 0.0
                or float(getattr(sampler, "frequency_penalty", 0.0)) != 0.0
            ):
                self._ineligible_reason = "draft_penalties"
            elif top_k <= 0 or top_k > self._head.rows:
                self._ineligible_reason = "invalid_top_k"
            elif not math.isfinite(temp) or temp <= 0.0:
                self._ineligible_reason = "invalid_temperature"
            self._mode = "sampled"
            self._temperature = temp
            self._top_k = top_k
            self._top_p = top_p
            if not self._ineligible_reason:
                if chain_plan is not None:
                    self._verify_plan = chain_plan
                else:
                    self._verify_plan = _device_chain.SampledChainPlan(
                        head=None,
                        ids_np=self._head.ids_np,
                        ids_mx=self._head.ids_mx,
                        rows=self._head.rows,
                        vocab_rows=self._head.vocab_rows,
                        top_k=self._top_k,
                        temperature=self._temperature,
                        top_p=self._top_p,
                        ascending=self._head.ascending,
                    )
            else:
                self._verify_plan = None

        shared_steps = getattr(rt, "_mtplx_qwen4_draft_compiled_steps", None)
        if not isinstance(shared_steps, OrderedDict):
            shared_steps = OrderedDict(shared_steps or ())
            object.__setattr__(rt, "_mtplx_qwen4_draft_compiled_steps", shared_steps)
        shared_adv = getattr(rt, "_mtplx_qwen4_draft_compiled_adv", None)
        if not isinstance(shared_adv, OrderedDict):
            shared_adv = OrderedDict(shared_adv or ())
            object.__setattr__(rt, "_mtplx_qwen4_draft_compiled_adv", shared_adv)
        self._compiled: OrderedDict[Any, Any] = shared_steps
        self._compiled_adv: OrderedDict[Any, Any] = shared_adv
        self._broken = ""
        if not self._ineligible_reason:
            if native_enabled():
                load_early()
            self._warm_lazy_kernels()
            self._register_pins()

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def is_compact_head(self) -> bool:
        return bool(self._head is not None and self._head.is_compact)

    @property
    def head_rows(self) -> int:
        return int(self._head.rows) if self._head is not None else 0

    @property
    def vocab_rows(self) -> int:
        return int(self._head.vocab_rows) if self._head is not None else 0

    @property
    def head_ids_np(self) -> np.ndarray | None:
        return self._head.ids_np if self._head is not None else None

    def _warm_lazy_kernels(self) -> None:
        """Warm lazy first-use GPU probes OUTSIDE ``mx.compile`` so tracing never evals."""

        if mx.default_device() != mx.gpu or not mx.metal.is_available():
            return
        for _mname, sub in self._mtp.named_modules():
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

    def _register_pins(self) -> None:
        assert self._head is not None
        from mlx.utils import tree_flatten

        # Materialize lazy sanitized MTP/head/embed weights before the first
        # mx.compile trace so recording never captures a lazy concat/copy of
        # a popped pre-fusion tensor.
        to_materialize: list[mx.array] = []
        seen_m: set[int] = set()
        for mod in (
            self._mtp,
            getattr(getattr(self._text, "model", None), "embed_tokens", None),
            getattr(self._text, "lm_head", None),
            getattr(self._text, "_mtplx_frspec_draft_head", None),
            getattr(self._text, "_mtplx_draft_lm_head", None),
        ):
            if mod is not None and hasattr(mod, "parameters"):
                for _k, val in tree_flatten(mod.parameters()):
                    if isinstance(val, mx.array) and id(val) not in seen_m:
                        seen_m.add(id(val))
                        to_materialize.append(val)
        if to_materialize:
            mx.eval(*to_materialize)
        pins: list[mx.array] = list(self._head.pin_arrays)
        if self._mode == "sampled":
            pins.append(_top_p_array(self._top_p))
            if self._top_k <= 1:
                pins.append(_int32_scalar_array(0))
            if (
                mx.metal.is_available()
                and mx.default_device() == mx.gpu
                and metal_topk_logprobs.MIN_VOCAB_SIZE <= self._head.rows <= metal_topk_logprobs.MAX_VOCAB_SIZE
                and metal_topk_logprobs.MIN_TOP_K <= self._top_k <= metal_topk_logprobs.MAX_TOP_K
            ):
                num_chunks = (self._head.rows + metal_topk_logprobs._CHUNK_SIZE - 1) // metal_topk_logprobs._CHUNK_SIZE
                inv_temp = metal_topk_logprobs._inv_temp_f32(self._temperature)
                meta = metal_topk_logprobs._meta_array(self._head.rows, num_chunks, self._top_k)
                params = metal_topk_logprobs._params_array(inv_temp)
                mx.eval(meta, params)
                pins.extend((meta, params))
        _register_extra_pins(self.rt, pins)

    # ------------------------------------------------------------ compiled graph

    def _get_compiled_step(
        self,
        *,
        mode: str,
        caps: tuple[int, ...],
        ratios: tuple[int, ...],
        kv_steps: tuple[int, ...],
        budgets: tuple[int, ...],
        has_rope_delta: bool,
        dtype: mx.Dtype,
    ) -> Callable[..., Any]:
        """Return a fixed-shape compiled single-step MTP function.

        Chaining ``D`` invocations of this compiled step inside one
        ``ReplaySite`` recording (with per-step ``mx.eval`` during recording
        only so MLX releases ``CommandEncoder`` temporaries and donates every
        QSA cache bank in place across all ``D`` steps) seals all ``D`` steps
        into ONE native ``Program`` that executes in ONE Metal command buffer
        with zero whole-bank copies and ``output_alias`` in place.
        """

        assert self._head is not None
        from .models.qwen4_exp import _qsa_dense_verify_fused_enabled

        qsa_fused = bool(_qsa_dense_verify_fused_enabled())
        key = (
            mode,
            caps,
            ratios,
            kv_steps,
            budgets,
            bool(has_rope_delta),
            str(dtype),
            self._head.identity_key,
            qsa_fused,
            self._top_k if mode == "sampled" else 0,
            round(self._temperature, 8) if mode == "sampled" else 0.0,
            round(self._top_p, 8) if mode == "sampled" else 1.0,
        )
        fn = self._compiled.get(key)
        if fn is not None:
            self._compiled.move_to_end(key)
            return fn

        from .models.qwen4_exp import _qsa_stock_rows_gather_kv

        text = self._text
        mtp = self._mtp
        embed_tokens = text.model.embed_tokens
        head = self._head
        num_layers = len(self._layers)
        temperature = self._temperature
        top_k = self._top_k
        top_p = self._top_p
        ids_mx = head.ids_mx
        ascending = head.ascending

        def _step_body(*args: mx.array):
            with compiled_step_body():
                widened = args[0]
                token = args[1]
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

                uniform_1d = args[arg_idx] if mode == "sampled" else None
                if mode == "sampled":
                    arg_idx += 1
                rope_delta_arr = args[arg_idx] if has_rope_delta else None
                if rope_delta_arr is not None:
                    for qsa in layer_caches:
                        qsa.rope_delta = rope_delta_arr

                tok_emb = embed_tokens(token)
                next_widened = mtp.fuse_and_run(widened, tok_emb, layer_caches)
                mixed = mtp.hyper_connection_mixer(next_widened)
                row_logits = head.project(mixed)

                next_offset = layer_caches[0].kv.cache[2]
                cache_outs: list[mx.array] = []
                for qsa in layer_caches:
                    cache_outs.extend(
                        (qsa.kv.cache[0], qsa.kv.cache[1], qsa.raw_keys, qsa.pooled)
                    )

                if mode == "logits":
                    return (row_logits, next_widened, next_offset, *cache_outs)

                row = row_logits.reshape(-1)
                if mode == "greedy":
                    next_tok = _device_greedy_pick(
                        row,
                        ids_mx=ids_mx,
                        ascending=ascending,
                    )
                    return (next_tok, next_widened, next_offset, *cache_outs)

                if mode == "greedy_metrics":
                    next_tok = _device_greedy_pick(
                        row,
                        ids_mx=ids_mx,
                        ascending=ascending,
                    )
                    metrics_k = max(1, min(20, int(row.shape[0])))
                    cand_local, cand_vals, cand_probs = _device_topk_support(
                        row,
                        top_k=metrics_k,
                        temperature=1.0,
                    )
                    return (
                        next_tok,
                        cand_local,
                        cand_vals,
                        cand_probs,
                        next_widened,
                        next_offset,
                        *cache_outs,
                    )

                assert uniform_1d is not None
                if (
                    mx.metal.is_available()
                    and mx.default_device() == mx.gpu
                    and 1 <= int(top_k) <= 64
                    and metal_topk_logprobs.supported(row, int(top_k))
                ):
                    cand_local, cand_logprobs, cand_vals = (
                        metal_topk_logprobs.fused_topk_logprobs_with_logits(
                            row,
                            int(top_k),
                            temperature=float(temperature),
                        )
                    )
                    top_p_arr = _top_p_array(top_p)
                    u_arr = uniform_1d.astype(mx.float32).reshape(1)
                    if ids_mx is not None:
                        next_tok, cand_probs = _pick_logprobs_kernel(int(top_k), True)(
                            inputs=[cand_local, cand_vals, cand_logprobs, ids_mx, u_arr, top_p_arr],
                            grid=(1, 1, 1),
                            threadgroup=(1, 1, 1),
                            output_shapes=[(1,), (int(top_k),)],
                            output_dtypes=[mx.int32, mx.float32],
                        )
                    else:
                        next_tok, cand_probs = _pick_logprobs_kernel(int(top_k), False)(
                            inputs=[cand_local, cand_vals, cand_logprobs, u_arr, top_p_arr],
                            grid=(1, 1, 1),
                            threadgroup=(1, 1, 1),
                            output_shapes=[(1,), (int(top_k),)],
                            output_dtypes=[mx.int32, mx.float32],
                        )
                else:
                    cand_local, cand_vals, cand_probs = _device_topk_support(
                        row,
                        top_k=top_k,
                        temperature=temperature,
                    )
                    next_tok = _device_inverse_cdf_pick(
                        cand_local,
                        cand_vals,
                        cand_probs,
                        uniform_1d,
                        top_k=top_k,
                        top_p=top_p,
                        ids_mx=ids_mx,
                        ascending=ascending,
                    )
                return (
                    next_tok,
                    cand_local,
                    cand_vals,
                    cand_probs,
                    next_widened,
                    next_offset,
                    *cache_outs,
                )

        compiled = mx.compile(_step_body)
        _lru_cache_put(self._compiled, key, compiled)
        return compiled

    def _get_compiled_advance(
        self,
        *,
        adv_rows: int,
        caps: tuple[int, ...],
        ratios: tuple[int, ...],
        kv_steps: tuple[int, ...],
        budgets: tuple[int, ...],
        has_rope_delta: bool,
        dtype: mx.Dtype,
    ) -> Callable[..., tuple[mx.array, ...]]:
        """Return a fixed-shape compiled cache-only advance function for ``adv_rows`` rows."""

        from .models.qwen4_exp import _qsa_dense_verify_fused_enabled

        qsa_fused = bool(_qsa_dense_verify_fused_enabled())
        key = (
            int(adv_rows),
            caps,
            ratios,
            kv_steps,
            budgets,
            bool(has_rope_delta),
            str(dtype),
            qsa_fused,
        )
        fn = self._compiled_adv.get(key)
        if fn is not None:
            self._compiled_adv.move_to_end(key)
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
        _lru_cache_put(self._compiled_adv, key, fn)
        return fn

    @staticmethod
    def _normalize_advance_inputs(
        widened: mx.array,
        token_id: int | mx.array,
        advance_hidden: mx.array | None,
        advance_tokens: Sequence[int] | np.ndarray | mx.array | None,
        hidden_window: mx.array | None,
    ) -> tuple[mx.array, mx.array, int]:
        """Pack optional advance rows + draft-0 inputs into one contiguous pair.

        Returns ``(all_hidden, all_tokens, adv_rows)`` where ``all_hidden`` has
        shape ``[1, adv_rows + 1, C*H]`` and ``all_tokens`` has shape
        ``[1, adv_rows + 1]`` int32. Combining advance + draft-0 into a single
        input buffer guarantees zero shared-buffer aliasing in ``ReplaySite``
        and allows callers holding ``verify_hidden[:, :W + 1, :]`` to pass
        ``hidden_window`` with zero copy and zero concat.
        """

        if advance_tokens is None:
            if hidden_window is not None:
                raise ValueError(
                    "advance_tokens is required when hidden_window is provided"
                )
            if advance_hidden is not None and int(advance_hidden.shape[1]) > 0:
                raise ValueError(
                    "advance_tokens is required when advance_hidden is non-empty"
                )
            if isinstance(token_id, mx.array):
                token_arr = token_id.reshape(1, 1).astype(mx.int32)
            else:
                token_arr = mx.array([[int(token_id)]], dtype=mx.int32)
            return widened, token_arr, 0

        if isinstance(advance_tokens, mx.array):
            adv_tok_mx = advance_tokens.reshape(1, -1).astype(mx.int32)
            adv_rows = int(adv_tok_mx.shape[1])
            adv_tok_list: list[int] | None = None
        else:
            adv_tok_list = [int(t) for t in advance_tokens]
            adv_rows = len(adv_tok_list)
            adv_tok_mx = None

        if adv_rows == 0:
            if advance_hidden is not None and int(advance_hidden.shape[1]) != 0:
                raise ValueError(
                    f"advance_hidden has {advance_hidden.shape[1]} rows for 0 advance_tokens"
                )
            if isinstance(token_id, mx.array):
                token_arr = token_id.reshape(1, 1).astype(mx.int32)
            else:
                token_arr = mx.array([[int(token_id)]], dtype=mx.int32)
            return widened, token_arr, 0

        if adv_tok_list is not None and not isinstance(token_id, mx.array):
            all_tokens = mx.array([[*adv_tok_list, int(token_id)]], dtype=mx.int32)
        else:
            tok_tail = (
                token_id.reshape(1, 1).astype(mx.int32)
                if isinstance(token_id, mx.array)
                else mx.array([[int(token_id)]], dtype=mx.int32)
            )
            tok_head = (
                adv_tok_mx
                if adv_tok_mx is not None
                else mx.array([adv_tok_list], dtype=mx.int32)
            )
            all_tokens = mx.concatenate([tok_head, tok_tail], axis=1)

        if hidden_window is not None:
            if (
                hidden_window.ndim != 3
                or int(hidden_window.shape[0]) != 1
                or int(hidden_window.shape[1]) != adv_rows + 1
            ):
                raise ValueError(
                    f"hidden_window must have shape [1, {adv_rows + 1}, C*H], "
                    f"got {tuple(hidden_window.shape)}"
                )
            all_hidden = (
                hidden_window
                if hidden_window.dtype == widened.dtype
                else hidden_window.astype(widened.dtype)
            )
        else:
            if advance_hidden is None:
                raise ValueError(
                    "advance_hidden or hidden_window is required when advance_tokens is non-empty"
                )
            if (
                advance_hidden.ndim != 3
                or int(advance_hidden.shape[0]) != 1
                or int(advance_hidden.shape[1]) != adv_rows
            ):
                raise ValueError(
                    f"advance_hidden must have shape [1, {adv_rows}, C*H], "
                    f"got {tuple(advance_hidden.shape)}"
                )
            adv_h = (
                advance_hidden
                if advance_hidden.dtype == widened.dtype
                else advance_hidden.astype(widened.dtype)
            )
            all_hidden = mx.concatenate([adv_h, widened], axis=1)

        return all_hidden, all_tokens, adv_rows

    # ------------------------------------------------------------ execution

    def _resolve_rope_delta(
        self,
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
            for layer in self._layers
        ):
            return None, None
        table, delta = vrope
        if table is not None and int(table.shape[1]) > 0:
            block_start = (int(offset) // max(1, int(ratio))) * max(1, int(ratio))
            if block_start < int(table.shape[1]):
                return None, "vision_mrope_table_overlap"
        return int(delta), None

    def _execute_graph(
        self,
        widened: mx.array,
        token_id: int | mx.array,
        mtp_cache: Sequence[Any],
        *,
        mode: str,
        depth: int,
        uniforms_mx: mx.array | None,
        committed: int | None,
        rope_delta: int | None,
        advance_hidden: mx.array | None = None,
        advance_tokens: Sequence[int] | np.ndarray | mx.array | None = None,
        hidden_window: mx.array | None = None,
    ) -> tuple[list[mx.array], int, int, bool] | None:
        if self._broken:
            return _decline(self._broken)
        if self._ineligible_reason:
            return _decline(self._ineligible_reason)
        if not mtp_cache or len(mtp_cache) != len(self._layers):
            return _decline("draft_layers")
        assert self._head is not None

        all_hidden, all_tokens, adv_rows = self._normalize_advance_inputs(
            widened,
            token_id,
            advance_hidden,
            advance_tokens,
            hidden_window,
        )
        if adv_rows > MAX_ADVANCE_ROWS:
            return _decline("advance_rows_too_large")

        total_rows = adv_rows + depth
        offsets: list[int] = []
        caps: list[int] = []
        ratios: list[int] = []
        kv_steps: list[int] = []
        budgets: list[int] = []
        for entry, layer in zip(mtp_cache, self._layers):
            if not hasattr(entry, "kv") or not hasattr(entry, "raw_keys"):
                return _decline("not_qsa_cache")
            off, cap, ratio, _modified = _prepare_qsa_layer_buffers(
                entry, layer, depth=total_rows, dtype=all_hidden.dtype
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

        resolved_delta, delta_decline = self._resolve_rope_delta(
            base_offset, ratios[0], rope_delta
        )
        if delta_decline is not None:
            return _decline(delta_decline)
        has_rope_delta = resolved_delta is not None

        offset_arr = mx.array(base_offset, dtype=mx.int32)

        adv_fn = (
            self._get_compiled_advance(
                adv_rows=adv_rows,
                caps=tuple(caps),
                ratios=tuple(ratios),
                kv_steps=tuple(kv_steps),
                budgets=tuple(budgets),
                has_rope_delta=has_rope_delta,
                dtype=all_hidden.dtype,
            )
            if adv_rows > 0
            else None
        )
        step_fn = self._get_compiled_step(
            mode=mode,
            caps=tuple(caps),
            ratios=tuple(ratios),
            kv_steps=tuple(kv_steps),
            budgets=tuple(budgets),
            has_rope_delta=has_rope_delta,
            dtype=all_hidden.dtype,
        )

        # Assemble inputs in fixed layout and drop container refs so MLX and
        # ReplaySite can donate/write cache banks in place.
        inputs: list[mx.array] = [all_hidden, all_tokens, offset_arr]
        for entry in mtp_cache:
            inputs.extend((entry.kv.keys, entry.kv.values, entry.raw_keys, entry.pooled))
            entry.kv.keys = None
            entry.kv.values = None
            entry.raw_keys = None
            entry.pooled = None
        if mode == "sampled":
            assert uniforms_mx is not None
            inputs.append(uniforms_mx)
        if has_rope_delta:
            inputs.append(mx.array([int(resolved_delta)], dtype=mx.int32))

        num_layers = len(self._layers)
        if mode == "logits":
            first_cache_out = 2
        elif mode == "greedy":
            first_cache_out = 1 + depth
        else:
            first_cache_out = 4 + depth

        windows: list[tuple[int, int, int, int, int]] = []
        for li in range(num_layers):
            in_base = 3 + 4 * li
            out_base = first_cache_out + 4 * li
            windows.extend(
                (
                    (in_base, 2, 2, total_rows, out_base),          # kv.keys [1, H_kv, cap, D]
                    (in_base + 1, 2, 2, total_rows, out_base + 1),  # kv.values [1, H_kv, cap, D]
                    (in_base + 2, 1, 2, total_rows, out_base + 2),  # raw_keys [1, cap, D_idx]
                )
            )

        from .models.qwen4_exp import _qsa_dense_verify_fused_enabled

        family = (
            "qwen4_draft",
            mode,
            int(depth),
            int(adv_rows),
            num_layers,
            str(all_hidden.dtype),
            self._head.identity_key,
            has_rope_delta,
            self._top_k if mode == "sampled" else 0,
            round(self._temperature, 8) if mode == "sampled" else 0.0,
            round(self._top_p, 8) if mode == "sampled" else 1.0,
            bool(_qsa_dense_verify_fused_enabled()),
        )
        geometry = (*family, tuple(caps))

        ticket = None
        if native_enabled():
            site = draft_site(self.rt)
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
            in_hidden = inputs[0]
            in_tokens = inputs[1]
            cur_offset = inputs[2]
            cur_caches = list(inputs[3 : 3 + 4 * num_layers])
            u_all = inputs[3 + 4 * num_layers] if mode == "sampled" else None
            rd_arr = inputs[-1] if has_rope_delta else None
            inputs.clear()

            step_hiddens: list[mx.array] = []
            step_preds: list[mx.array] = []
            step_locals: list[mx.array] = []
            step_vals: list[mx.array] = []
            step_probs: list[mx.array] = []
            out_logits: mx.array | None = None
            adv_args: list[mx.array] = []
            step_args: list[mx.array] = []

            try:
                if adv_rows > 0:
                    assert adv_fn is not None
                    adv_hid = in_hidden[:, :adv_rows, :]
                    adv_tok = in_tokens[:, :adv_rows]
                    cur_widened = in_hidden[:, adv_rows : adv_rows + 1, :]
                    cur_token = in_tokens[:, adv_rows : adv_rows + 1]
                    in_hidden = None
                    in_tokens = None

                    adv_args = [adv_hid, adv_tok, cur_offset, *cur_caches]
                    cur_caches = []
                    if rd_arr is not None:
                        adv_args.append(rd_arr)
                    adv_out = adv_fn(*adv_args)
                    adv_args.clear()
                    adv_hid = None
                    adv_tok = None
                    cur_offset = adv_out[0]
                    cur_caches = list(adv_out[1:])
                    adv_out = None
                    # Release MLX command-encoder refs before draft step 0 so
                    # every QSA bank is donated in place across advance -> draft.
                    mx.eval(cur_offset, *cur_caches)
                else:
                    cur_widened = in_hidden
                    cur_token = in_tokens
                    in_hidden = None
                    in_tokens = None

                for d in range(depth):
                    step_args = [cur_widened, cur_token, cur_offset, *cur_caches]
                    cur_caches = []
                    if mode == "sampled":
                        assert u_all is not None
                        step_args.append(u_all[d : d + 1])
                    if rd_arr is not None:
                        step_args.append(rd_arr)

                    step_out = step_fn(*step_args)
                    step_args.clear()

                    if mode == "logits":
                        out_logits = step_out[0]
                        next_widened = step_out[1]
                        cur_offset = step_out[2]
                        cur_caches = list(step_out[3:])
                        step_out = None
                        step_hiddens.append(next_widened)
                    elif mode == "greedy":
                        next_tok = step_out[0]
                        next_widened = step_out[1]
                        cur_offset = step_out[2]
                        cur_caches = list(step_out[3:])
                        step_out = None
                        step_preds.append(next_tok)
                        step_hiddens.append(next_widened)
                        if d + 1 < depth:
                            cur_widened = next_widened
                            cur_token = next_tok.reshape(1, 1)
                            mx.eval(cur_widened, cur_token, cur_offset, *cur_caches)
                    else:
                        next_tok = step_out[0]
                        cand_local = step_out[1]
                        cand_vals = step_out[2]
                        cand_probs = step_out[3]
                        next_widened = step_out[4]
                        cur_offset = step_out[5]
                        cur_caches = list(step_out[6:])
                        step_out = None
                        step_preds.append(next_tok)
                        step_locals.append(cand_local)
                        step_vals.append(cand_vals)
                        step_probs.append(cand_probs)
                        step_hiddens.append(next_widened)
                        if d + 1 < depth:
                            cur_widened = next_widened
                            cur_token = next_tok.reshape(1, 1)
                            mx.eval(
                                cur_widened,
                                cur_token,
                                cur_offset,
                                cand_local,
                                cand_vals,
                                cand_probs,
                                *cur_caches,
                            )

                if mode == "logits":
                    assert out_logits is not None
                    outputs = [out_logits, step_hiddens[0], *cur_caches]
                elif mode == "greedy":
                    pred_ids = (
                        step_preds[0]
                        if depth == 1
                        else mx.concatenate(step_preds, axis=0)
                    )
                    outputs = [pred_ids, *step_hiddens, *cur_caches]
                else:
                    pred_ids = (
                        step_preds[0]
                        if depth == 1
                        else mx.concatenate(step_preds, axis=0)
                    )
                    support_k = int(step_locals[0].size)
                    cand_locals_out = (
                        step_locals[0].reshape(1, support_k)
                        if depth == 1
                        else mx.stack(step_locals, axis=0)
                    )
                    cand_vals_out = (
                        step_vals[0].reshape(1, support_k)
                        if depth == 1
                        else mx.stack(step_vals, axis=0)
                    )
                    cand_probs_out = (
                        step_probs[0].reshape(1, support_k)
                        if depth == 1
                        else mx.stack(step_probs, axis=0)
                    )
                    outputs = [
                        pred_ids,
                        cand_locals_out,
                        cand_vals_out,
                        cand_probs_out,
                        *step_hiddens,
                        *cur_caches,
                    ]
                cur_caches.clear()
                cur_widened = None
                cur_token = None
                cur_offset = None
            except Exception as exc:  # noqa: BLE001 - restore caches and fall back cleanly
                if len(cur_caches) == 4 * num_layers:
                    restore = cur_caches
                elif len(step_args) >= 3 + 4 * num_layers:
                    restore = step_args[3 : 3 + 4 * num_layers]
                else:
                    restore = adv_args[3 : 3 + 4 * num_layers]
                if len(restore) == 4 * num_layers:
                    for li, entry in enumerate(mtp_cache):
                        base = 4 * li
                        entry.kv.keys = restore[base]
                        entry.kv.values = restore[base + 1]
                        entry.raw_keys = restore[base + 2]
                        entry.pooled = restore[base + 3]
                if ticket is not None:
                    ticket.abandon("trace_failed", repr(exc)[:200])
                self._broken = f"trace_failed:{type(exc).__name__}"
                print(
                    f"[mtplx] qwen4 draft program off for this process: {exc!r}"[:300],
                    flush=True,
                )
                return _decline(self._broken)

        if ticket is not None:
            ticket.finish(outputs)
        if not native_used and (ticket is None or ticket.kind == "fallback"):
            mx.eval(*outputs)

        # Install updated cache leaves back into QSACache entries.
        new_offset = base_offset + total_rows
        for li, entry in enumerate(mtp_cache):
            out_base = first_cache_out + 4 * li
            entry.kv.keys = outputs[out_base]
            entry.kv.values = outputs[out_base + 1]
            entry.raw_keys = outputs[out_base + 2]
            entry.pooled = outputs[out_base + 3]
            entry.kv.offset = new_offset
            entry.pooled_len = new_offset // ratios[li]
            entry.pooled_f32_t = None

        return outputs, base_offset, adv_rows, native_used

    def run_chain(
        self,
        widened: mx.array,
        token_id: int | mx.array,
        mtp_cache: Sequence[Any],
        *,
        uniforms: Sequence[float] | np.ndarray | mx.array | None = None,
        committed: int | None = None,
        rope_delta: int | None = None,
        advance_hidden: mx.array | None = None,
        advance_tokens: Sequence[int] | np.ndarray | mx.array | None = None,
        hidden_window: mx.array | None = None,
        include_confidence: bool = False,
    ) -> Qwen4DraftChainResult | None:
        """Execute optional cache-only advance (``W`` rows) + ``self.depth`` draft steps in ONE CB.

        When ``advance_tokens`` (with ``advance_hidden`` or ``hidden_window``)
        is supplied, advances the MTP ``QSACache`` by those ``W`` committed
        verified rows and immediately runs all ``self.depth`` draft steps
        inside ONE ``ReplaySite("qwen4.draft")`` native Metal command buffer
        with zero eager Python re-forward and zero host sync between advance
        and draft.

        In sampled mode, ``uniforms`` must provide ``self.depth`` host float64
        uniforms drawn from the request RNG in step order. Every device pick is
        verified in float64 via :func:`qwen4_draft_device_chain.host_distribution`
        and :func:`qwen4_draft_device_chain.host_pick`; any boundary disagreement
        sets ``cut_at`` and trims the QSA cache back to
        ``base_offset + adv_rows + cut_at + 1`` (preserving all committed
        advanced rows).
        """

        depth = self.depth
        mode = self._mode
        uniforms_host: list[float] | None = None
        uniforms_mx: mx.array | None = None

        if mode == "sampled":
            if uniforms is None:
                raise ValueError("uniforms are required for sampled Qwen4DraftProgram")
            if isinstance(uniforms, mx.array):
                uniforms_host = [float(x) for x in np.asarray(uniforms, dtype=np.float64).reshape(-1).tolist()]
            else:
                uniforms_host = [float(x) for x in uniforms]
            if len(uniforms_host) != depth:
                raise ValueError(
                    f"expected {depth} uniforms for depth={depth}, got {len(uniforms_host)}"
                )
            uniforms_mx = mx.array(uniforms_host, dtype=mx.float32)

        exec_mode = "greedy_metrics" if (mode == "greedy" and include_confidence) else mode
        executed = self._execute_graph(
            widened,
            token_id,
            mtp_cache,
            mode=exec_mode,
            depth=depth,
            uniforms_mx=uniforms_mx,
            committed=committed,
            rope_delta=rope_delta,
            advance_hidden=advance_hidden,
            advance_tokens=advance_tokens,
            hidden_window=hidden_window,
        )
        if executed is None:
            return None
        outputs, _base_offset, adv_rows, native_used = executed

        _REPORT["chains"] += 1
        _REPORT["modes"][mode] = _REPORT["modes"].get(mode, 0) + 1
        _REPORT["depths"][depth] = _REPORT["depths"].get(depth, 0) + 1
        if adv_rows > 0:
            _REPORT["fused_advances"] += 1
            _REPORT["advance_rows"] += adv_rows
        if native_used:
            _REPORT["native_chains"] += 1
        else:
            _REPORT["compiled_chains"] += 1

        if mode == "greedy":
            predicted_ids = [
                int(x) for x in np.asarray(outputs[0], dtype=np.int64).reshape(-1).tolist()
            ]
            if exec_mode == "greedy_metrics":
                raw_support = (
                    np.asarray(outputs[1], dtype=np.int64),
                    np.asarray(outputs[2], dtype=np.float32),
                    np.asarray(outputs[3], dtype=np.float64),
                )
                hiddens = list(outputs[4 : 4 + depth])
            else:
                raw_support = None
                hiddens = list(outputs[1 : 1 + depth])
            _REPORT["steps"] += depth
            return Qwen4DraftChainResult(
                tokens=list(predicted_ids),
                distributions=[None] * depth,
                hiddens=hiddens,
                predicted_ids=predicted_ids,
                raw_support=raw_support,
                cut_at=None,
                native_used=native_used,
                advanced_rows=adv_rows,
            )

        # Sampled mode: host float64 verification & rollback on any boundary disagreement.
        assert self._verify_plan is not None and uniforms_host is not None
        predicted_ids = [
            int(x) for x in np.asarray(outputs[0], dtype=np.int64).reshape(-1).tolist()
        ]
        cand_locals_np = np.asarray(outputs[1], dtype=np.int64)
        cand_vals_np = np.asarray(outputs[2], dtype=np.float32)
        cand_probs_np = np.asarray(outputs[3], dtype=np.float64)
        step_hiddens = list(outputs[4 : 4 + depth])

        tokens: list[int] = []
        distributions: list[SparseDistribution | None] = []
        hiddens: list[mx.array] = []
        cut_at: int | None = None

        for d in range(depth):
            dist = _device_chain.host_distribution(
                self._verify_plan,
                cand_locals_np[d],
                cand_vals_np[d],
                cand_probs_np[d],
            )
            if dist is None:
                # Non-finite logits: roll back speculative draft rows cleanly before raising.
                for entry in mtp_cache:
                    entry.trim(depth)
                    mx.eval(entry.raw_keys, entry.pooled)
                raise ValueError("non-finite draft logits in Qwen4DraftProgram")
            host_tok = _device_chain.host_pick(dist, uniforms_host[d])
            tokens.append(int(host_tok))
            distributions.append(dist)
            hiddens.append(step_hiddens[d])
            if int(host_tok) != predicted_ids[d]:
                cut_at = d
                trim_n = depth - (d + 1)
                if trim_n > 0:
                    for entry in mtp_cache:
                        entry.trim(trim_n)
                        mx.eval(entry.raw_keys, entry.pooled)
                _REPORT["cuts"] += 1
                break

        _REPORT["steps"] += len(tokens)
        return Qwen4DraftChainResult(
            tokens=tokens,
            distributions=distributions,
            hiddens=hiddens,
            predicted_ids=predicted_ids,
            raw_support=(cand_locals_np, cand_vals_np, cand_probs_np),
            cut_at=cut_at,
            native_used=native_used,
            advanced_rows=adv_rows,
        )

    def step(
        self,
        widened: mx.array,
        token_id: int | mx.array,
        mtp_cache: Sequence[Any],
        *,
        uniform: float | None = None,
        committed: int | None = None,
        rope_delta: int | None = None,
        advance_hidden: mx.array | None = None,
        advance_tokens: Sequence[int] | np.ndarray | mx.array | None = None,
        hidden_window: mx.array | None = None,
    ) -> Qwen4DraftChainResult | None:
        """Convenience single-step entry point for ``depth == 1``."""

        if self.depth != 1:
            raise ValueError(f"step() requires depth=1, got depth={self.depth}")
        uniforms = None if uniform is None else [float(uniform)]
        return self.run_chain(
            widened,
            token_id,
            mtp_cache,
            uniforms=uniforms,
            committed=committed,
            rope_delta=rope_delta,
            advance_hidden=advance_hidden,
            advance_tokens=advance_tokens,
            hidden_window=hidden_window,
        )

    def step_logits(
        self,
        widened: mx.array,
        token_id: int | mx.array,
        mtp_cache: Sequence[Any],
        *,
        committed: int | None = None,
        rope_delta: int | None = None,
        advance_hidden: mx.array | None = None,
        advance_tokens: Sequence[int] | np.ndarray | mx.array | None = None,
        hidden_window: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, bool] | None:
        """Single-step (``D=1``) native draft returning ``(logits, next_widened, native_used)``.

        Updates ``mtp_cache`` in place (after any optional fused advance rows)
        and returns the compact FR-Spec row (when FR-Spec is active) or full
        vocabulary logits ``[1, 1, rows]``.
        """

        executed = self._execute_graph(
            widened,
            token_id,
            mtp_cache,
            mode="logits",
            depth=1,
            uniforms_mx=None,
            committed=committed,
            rope_delta=rope_delta,
            advance_hidden=advance_hidden,
            advance_tokens=advance_tokens,
            hidden_window=hidden_window,
        )
        if executed is None:
            return None
        outputs, _base_offset, adv_rows, native_used = executed
        _REPORT["chains"] += 1
        _REPORT["steps"] += 1
        _REPORT["modes"]["logits"] = _REPORT["modes"].get("logits", 0) + 1
        _REPORT["depths"][1] = _REPORT["depths"].get(1, 0) + 1
        if adv_rows > 0:
            _REPORT["fused_advances"] += 1
            _REPORT["advance_rows"] += adv_rows
        if native_used:
            _REPORT["native_chains"] += 1
        else:
            _REPORT["compiled_chains"] += 1
        return outputs[0], outputs[1], native_used


def _chain_plan_cache_key(chain_plan: Any | None) -> tuple[Any, ...] | None:
    """Semantic cache key for a ``SampledChainPlan`` that stays stable across requests.

    ``qwen4_draft_device_chain.claim`` allocates a fresh ``SampledChainPlan``
    per request; keying on ``id(chain_plan)`` forced a new ``Qwen4DraftProgram``
    and fresh ``mx.compile`` trace (with fresh constant Metal buffers) on every
    sampled request, causing cross-request ``signature_unstable`` refusals on
    scalar constants (e.g. ``ss_Minimumint32``) in ``ReplaySite``.
    """

    if chain_plan is None:
        return None
    head = getattr(chain_plan, "head", None)
    ids_mx = getattr(chain_plan, "ids_mx", None)
    return (
        id(head),
        id(ids_mx),
        int(getattr(chain_plan, "rows", 0)),
        int(getattr(chain_plan, "vocab_rows", 0)),
        bool(getattr(chain_plan, "ascending", True)),
        int(getattr(chain_plan, "top_k", 0)),
        round(float(getattr(chain_plan, "temperature", 0.0)), 8),
        round(float(getattr(chain_plan, "top_p", 1.0)), 8),
    )


def for_request(
    rt: Any,
    *,
    depth: int,
    draft_sampler: SamplerConfig | None,
    chain_plan: Any | None = None,
    why_not: dict[str, Any] | None = None,
) -> Qwen4DraftProgram | None:
    """Return a cached ``Qwen4DraftProgram`` for a request, or ``None`` if declined."""

    def refuse(reason: str) -> None:
        if why_not is not None:
            why_not["reason"] = reason
        _decline(reason)
        return None

    if not enabled():
        return refuse("switched_off")
    if int(depth) < 1:
        return refuse("invalid_depth")
    cached = getattr(rt, "_mtplx_qwen4_draft_programs", None)
    if cached is None:
        cached = OrderedDict()
        object.__setattr__(rt, "_mtplx_qwen4_draft_programs", cached)
    temp = 0.0 if draft_sampler is None else float(draft_sampler.temperature)
    top_k = 0 if draft_sampler is None else int(draft_sampler.top_k)
    top_p = 1.0 if draft_sampler is None else float(draft_sampler.top_p)
    key = (int(depth), temp, top_k, top_p, _chain_plan_cache_key(chain_plan))
    program = cached.get(key)
    if program is None:
        program = Qwen4DraftProgram(
            rt,
            depth=int(depth),
            sampler=draft_sampler,
            chain_plan=chain_plan,
        )
        if program._ineligible_reason:
            return refuse(program._ineligible_reason)
        cached[key] = program
        if isinstance(cached, OrderedDict):
            cached.move_to_end(key)
            while len(cached) > 16:
                cached.popitem(last=False)
        elif len(cached) > 16:
            cached.pop(next(iter(cached)), None)
    elif isinstance(cached, OrderedDict):
        cached.move_to_end(key)
    if why_not is not None:
        why_not["reason"] = "admitted"
    return program


def clear_runtime_caches(rt: Any | None) -> int:
    """Drop cached ``Qwen4DraftProgram`` instances attached to ``rt`` (#546)."""
    if rt is None:
        return 0
    cached = getattr(rt, "_mtplx_qwen4_draft_programs", None)
    if isinstance(cached, dict):
        cleared = len(cached)
        cached.clear()
        return cleared
    return 0


__all__ = [
    "DRAFT_SITE",
    "HISTORY_STEP",
    "MAX_ADVANCE_ROWS",
    "NATIVE_SWITCH",
    "Qwen4DraftChainResult",
    "Qwen4DraftProgram",
    "SWITCH",
    "draft_site",
    "enabled",
    "for_request",
    "native_enabled",
    "report",
    "reset_report",
]
