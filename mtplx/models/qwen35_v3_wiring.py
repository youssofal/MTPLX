# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""MTPLX v3 Pure-Metal Kernel Wiring for Qwen 4B / 9B / 27B Dense/Hybrid Models.

Wires all three Wave 2 pure-Metal dense/hybrid kernels into loaded ``qwen3_5`` /
``qwen3_8`` trunks (4B, 9B, 27B, and synthetic small-dim configs) with strict
Founder Law 1 (Vision fast-lane parity), Law 2 (cell-fenced defaults, zero
M=1 or prefill regressions), and zero S-Mode import/allocation overhead when
``compute_mode == "lossless"``:

1. ``v3_gdn_tree`` (Class C): single-dispatch tree & chain GDN verification +
   exact zero-bleed ``gdn_commit_path`` across arbitrary ``(B, Hv, Hk, Dv, Dk, W)``
   (4B ``16/32``, 9B ``16/32``, 27B ``16/48``) on Metal 4.0 NAX/MPP, M5 Ultra
   lock-free ``split_k``, and M1-M4 portable SIMD.
2. ``v3_gqa_paged_attend`` (Class C): pre-reserved ``DIM_MAJOR_V`` paged causal
   and tree GQA attention with M5 Ultra dual-die ``>=160`` TG ``split_kv`` and
   M1-M4 portable SIMD, preserving M1/M2 FP16 64K+ and small-Mac capability
   fences as well as ``dense_mrope`` Law 1 image rotary positions.
3. ``v3_dense_mlp`` (Class C): strict Law 2 cell-fenced pure-Metal SwiGLU GEMV
   for verify widths ``4 <= M <= 8`` (measured ``1.15x-2.32x`` faster on 4B/27B
   Q4/Q8), strictly preserving stock MLX / Class-A ``dense_mlp`` on ``M == 1``
   decode and MLX NAX QMM on ``M > 8`` prefill.
4. Opt-in S-Mode hooks (strictly lazy-imported, zero pipelines & zero bytes
   when ``compute_mode == "lossless"``):
   - Tiered rotated KV (``TieredRotKVCache``: ``rot_int8`` / ``rot_k5v4``)
   - Block-32 ``Dv``-axis GDN recurrent state compression
   - Prefill-only dynamic INT8 activation linear (``W4A8`` / ``W8A8``)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import logging
from threading import Lock
from typing import Any, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn

from mtplx.backends import fences
from mtplx.engine.contracts import (
    BANK_SCHEMA_VERSION,
    ComputeMode,
    KvLayout,
    parse_compute_mode,
)

logger = logging.getLogger(__name__)

__all__ = [
    "V3DenseWiringReport",
    "V3PagedKvLayerState",
    "V3SModeDenseContext",
    "commit_gdn_tree_layer",
    "install_v3_dense_wiring",
    "reset_v3_dense_route_counts",
    "uninstall_v3_dense_wiring",
    "v3_dense_route_counts",
    "v3_paged_attention_layer",
    "v3_tree_verify_and_commit",
    "v3_wiring_receipt",
    "verify_gdn_tree_layer",
]

_COUNT_LOCK = Lock()
_ROUTE_COUNTS: Counter[str] = Counter()


def _count(key: str, n: int = 1) -> None:
    with _COUNT_LOCK:
        _ROUTE_COUNTS[key] += int(n)


def v3_dense_route_counts() -> dict[str, int]:
    """Snapshot of explicit V3 dense/hybrid wiring engagement & decline counters."""

    with _COUNT_LOCK:
        return dict(_ROUTE_COUNTS)


def reset_v3_dense_route_counts() -> None:
    """Reset process-wide V3 dense wiring counters (intended for tests)."""

    with _COUNT_LOCK:
        _ROUTE_COUNTS.clear()


def _is_gpu_metal() -> bool:
    return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)


def _chip_supports_bfloat() -> bool:
    """True on Apple9+ (M3-M6) or when architecture is unknown; False on M1/M2 (Apple7/Apple8)."""

    from mtplx import nax_detect

    spec = fences.classify_apple_chip_tier(gpu_arch=nax_detect.gpu_architecture())
    return True if spec is None else bool(spec.supports_bfloat)


def _effective_force_simd(
    force_simd: bool | None,
    *,
    site: str,
    warn_on_override: bool = True,
) -> bool:
    """Resolve ``force_simd`` honoring ``nax_detect.nax_available()`` (Apple10+ NAX & fallback switch)."""

    from mtplx import nax_detect

    if not nax_detect.nax_available():
        if warn_on_override and force_simd is False:
            reason = "nax_unavailable_forced_simd"
            _count(f"{site}.{reason}")
            fences.count_decline(site, reason)
            logger.warning(
                "%s: force_simd=False requested while NAX is unavailable; forcing portable SIMD path",
                site,
            )
        return True
    return bool(force_simd) if force_simd is not None else False


def _unwrap_text_inner(model_or_runtime: Any) -> tuple[Any, Any, list[Any]]:
    """Return ``(model, text_model, layers)`` from either a runtime or a model."""

    model = getattr(model_or_runtime, "model", model_or_runtime)
    text_model = getattr(model, "language_model", model)
    inner = getattr(text_model, "model", text_model)
    layers = list(getattr(inner, "layers", ()) or ())
    return model, text_model, layers


def _config_from_model(model_or_runtime: Any, explicit_config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if explicit_config is not None:
        return dict(explicit_config)
    model, text_model, _ = _unwrap_text_inner(model_or_runtime)
    for obj in (model_or_runtime, model, text_model):
        cfg = getattr(obj, "config", None)
        if isinstance(cfg, Mapping) and cfg:
            return dict(cfg)
    args = getattr(text_model, "args", None)
    if args is not None and hasattr(args, "__dict__"):
        text_dict = {
            k: v for k, v in vars(args).items() if not str(k).startswith("_")
        }
        text_dict.setdefault("model_type", "qwen3_5_text")
        outer_mt = str(getattr(model, "model_type", "") or "qwen3_5")
        out: dict[str, Any] = {"model_type": outer_mt, "text_config": text_dict}
        if hasattr(model, "vision_tower") or getattr(model_or_runtime, "vision_tower", None) is not None:
            out["vision_config"] = {}
        return out
    return {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}}


# ---------------------------------------------------------------------------
# 1. Opt-In S-Mode Context (ZERO Import / Allocation Overhead When Lossless)
# ---------------------------------------------------------------------------


class V3SModeDenseContext:
    """Lazy opt-in S-Mode hooks for dense/hybrid Qwen layers.

    Guarantees P1-15 lossless isolation: constructing this object with
    ``ComputeMode.LOSSLESS`` never imports ``mtplx.smode.*`` GPU modules,
    builds 0 Metal pipelines, and allocates 0 GPU bytes.
    """

    def __init__(
        self,
        compute_mode: ComputeMode | str | None = ComputeMode.LOSSLESS,
        *,
        model_type: str = "qwen3_5",
        num_recurrent_layers: int = 0,
        vision_is_fp16_sibling: bool = False,
    ) -> None:
        self.compute_mode: ComputeMode = parse_compute_mode(compute_mode)
        self.model_type = str(model_type)
        self.profile: Any | None = None
        if self.compute_mode != ComputeMode.LOSSLESS:
            # Pure-Python profile module only — zero MLX / Metal compilation here.
            from mtplx.smode.profile import build_smode_profile

            self.profile = build_smode_profile(
                self.compute_mode,
                model_type=self.model_type,
                has_qsa=False,
                num_recurrent_layers=int(num_recurrent_layers),
                vision_is_fp16_sibling=bool(vision_is_fp16_sibling),
            )

    @property
    def active(self) -> bool:
        return self.profile is not None and bool(self.profile.is_smode)

    def make_tiered_kv_cache(
        self,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int = 64,
    ) -> Any:
        if not self.active:
            raise RuntimeError("S-Mode tiered rotated KV cache requested while compute_mode == lossless")
        from mtplx.smode.kv_tiered_rot import TieredRotKVCache

        return TieredRotKVCache(
            self.profile,
            num_q_heads=int(num_q_heads),
            num_kv_heads=int(num_kv_heads),
            head_dim=int(head_dim),
            page_size=int(page_size),
        )

    def compress_gdn_state(
        self,
        state: mx.array,
        *,
        bits: int | None = None,
        force_simd: bool = False,
    ) -> Any:
        if not self.active:
            raise RuntimeError("S-Mode GDN Dv compression requested while compute_mode == lossless")
        from mtplx.smode.gdn_state_dv import quantize_gdn_state_dv

        _count("gdn.smode_dv_quantize")
        eff_simd = _effective_force_simd(force_simd, site="gdn.smode_dv", warn_on_override=False)
        return quantize_gdn_state_dv(state, self.profile, bits=bits, force_simd=eff_simd)

    def decompress_gdn_state(self, compressed: Any, *, force_simd: bool = False) -> mx.array:
        if not self.active:
            raise RuntimeError("S-Mode GDN Dv decompression requested while compute_mode == lossless")
        from mtplx.smode.gdn_state_dv import dequantize_gdn_state_dv

        _count("gdn.smode_dv_dequantize")
        eff_simd = _effective_force_simd(force_simd, site="gdn.smode_dv", warn_on_override=False)
        return dequantize_gdn_state_dv(compressed, self.profile, force_simd=eff_simd)

    def maybe_prefill_w4a8_linear(
        self,
        x: mx.array,
        proj: Any,
        *,
        phase: str,
        request_prompt_len: int,
        force_simd: bool = False,
    ) -> mx.array | None:
        """Execute prefill-only W4A8/W8A8 projection when S-Mode is active and eligible."""

        if not self.active or self.profile is None or not self.profile.prefill_w4a8_enabled:
            return None
        import os
        from mtplx.engine.contracts import ChipTier

        if (
            self.profile.chip_tier == ChipTier.M5_NAX
            and (os.environ.get("MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX", "").strip() != "1")
        ):
            return None
        if not isinstance(proj, nn.QuantizedLinear):
            return None
        bits = int(getattr(proj, "bits", 0) or 0)
        gs = int(getattr(proj, "group_size", 0) or 0)
        if bits not in (4, 8) or gs not in (32, 64):
            return None
        from mtplx.smode.prefill_w4a8 import prefill_w4a8_linear

        lead_shape = tuple(int(d) for d in x.shape[:-1])
        k_dim = int(x.shape[-1])
        x_2d = mx.contiguous(x.reshape(-1, k_dim))
        out_2d = prefill_w4a8_linear(
            x_2d,
            proj.weight,
            proj.scales,
            proj.biases,
            self.profile,
            phase=phase,
            request_prompt_len=int(request_prompt_len),
            w_bits=bits,
            group_size=gs,
            xor_recentered=False,
            allow_refusal_return_none=True,
            force_simd=_effective_force_simd(force_simd, site="mlp.smode_prefill_w4a8", warn_on_override=False),
        )
        if out_2d is None:
            return None
        _count("mlp.smode_prefill_w4a8")
        return out_2d.reshape(*lead_shape, int(proj.weight.shape[0]))


# ---------------------------------------------------------------------------
# 2. Pure-Metal v3_gdn_tree Verification & Zero-Bleed Commit on GatedDeltaNet
# ---------------------------------------------------------------------------


def _tree_causal_conv1d(
    conv1d_weight: mx.array,
    qkv: mx.array,
    conv_state: mx.array,
    parents: Sequence[int],
) -> mx.array:
    """Exact depthwise causal 1D convolution over arbitrary tree ancestor paths.

    ``qkv`` is ``[B, W, C]``, ``conv_state`` is ``[B, K-1, C]``, and
    ``conv1d_weight`` has mlx-lm layout ``[C, K, 1]`` (or ``[C, 1, K]``).
    Returns ``nn.silu(conv_out)`` of shape ``[B, W, C]`` with zero sibling bleed.
    """

    B, W, C = (int(d) for d in qkv.shape)
    K = int(conv_state.shape[1]) + 1
    w_arr = conv1d_weight
    if w_arr.ndim == 3 and int(w_arr.shape[1]) == K and int(w_arr.shape[2]) == 1:
        w_kc = w_arr[:, :, 0].T  # [K, C]
    elif w_arr.ndim == 3 and int(w_arr.shape[2]) == K and int(w_arr.shape[1]) == 1:
        w_kc = w_arr[:, 0, :].T  # [K, C]
    else:
        w_kc = w_arr.reshape(C, K).T
    w_kc_f32 = w_kc.astype(mx.float32)

    is_chain = all(int(parents[i]) == i - 1 for i in range(W))
    if is_chain:
        conv_in = mx.concatenate([conv_state, qkv], axis=1)  # [B, K-1+W, C]
        acc = mx.zeros((B, W, C), dtype=mx.float32)
        for tap in range(K):
            acc = acc + conv_in[:, tap : tap + W, :].astype(mx.float32) * w_kc_f32[tap][None, None, :]
        return nn.silu(acc.astype(qkv.dtype))

    # General tree path: gather K-tap ancestor history strictly per node w.
    # History table [conv_state[0..K-2], qkv[0..W-1]] -> indices 0..(K-2+W).
    hist = mx.concatenate([conv_state, qkv], axis=1)
    idx_rows: list[list[int]] = []
    for node in range(W):
        anc: list[int] = []
        cur = int(node)
        while cur >= 0 and len(anc) < K:
            anc.append((K - 1) + cur)
            cur = int(parents[cur])
        need_pre = K - len(anc)
        pre_start = max(0, (K - 1) - need_pre)
        taps = list(range(pre_start, K - 1)) + list(reversed(anc))
        if len(taps) < K:
            taps = [0] * (K - len(taps)) + taps
        idx_rows.append(taps[-K:])
    idx_mx = mx.array(idx_rows, dtype=mx.int32)  # [W, K]
    gathered = mx.take(hist, idx_mx.reshape(-1), axis=1).reshape(B, W, K, C)
    acc = mx.sum(gathered.astype(mx.float32) * w_kc_f32[None, None, :, :], axis=2)
    return nn.silu(acc.astype(qkv.dtype))


def verify_gdn_tree_layer(
    gdn: Any,
    inputs: mx.array,
    *,
    parent_idx: mx.array | Sequence[int] | None = None,
    conv_state: mx.array | None = None,
    delta_state: mx.array | None = None,
    cache: Any | None = None,
    split_k: int | None = None,
    force_simd: bool | None = None,
    smode_ctx: V3SModeDenseContext | None = None,
) -> tuple[mx.array, dict[str, Any]]:
    """Run pure-Metal ``v3_gdn_tree`` verification on a dense Qwen ``GatedDeltaNet`` layer.

    Never mutates ``cache`` during speculative verification; returns
    ``(out [B, W, H], commit_payload)`` so ``commit_gdn_tree_layer`` advances
    ``(conv_state, delta_state)`` strictly along accepted rows with zero bleed.
    """

    from mtplx.kernels.v3_gdn_tree import (
        gdn_compute_decay_beta,
        gdn_tree_supported,
        gdn_tree_verify_gated,
    )

    B, W, _ = (int(d) for d in inputs.shape)
    if parent_idx is None:
        parents = [w - 1 for w in range(W)]
    elif isinstance(parent_idx, mx.array):
        parents = [int(x) for x in parent_idx.reshape(-1).tolist()]
    else:
        parents = [int(x) for x in parent_idx]
    if len(parents) != W:
        raise ValueError(f"parent_idx length {len(parents)} != W={W}")

    qkv = gdn.in_proj_qkv(inputs)
    z = gdn.in_proj_z(inputs).reshape(B, W, gdn.num_v_heads, gdn.head_v_dim)
    b = gdn.in_proj_b(inputs)
    a = gdn.in_proj_a(inputs)

    if conv_state is None:
        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (B, gdn.conv_kernel_size - 1, gdn.conv_dim),
                dtype=inputs.dtype,
            )

    if delta_state is None:
        if cache is not None and cache[1] is not None:
            raw_state = cache[1]
            # Support opt-in S-Mode Dv-compressed state transparently when active.
            if smode_ctx is not None and smode_ctx.active and not isinstance(raw_state, mx.array):
                delta_state = smode_ctx.decompress_gdn_state(raw_state, force_simd=bool(force_simd))
            else:
                delta_state = raw_state
        else:
            delta_state = mx.zeros(
                (B, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim),
                dtype=mx.float32,
            )

    conv_out = _tree_causal_conv1d(gdn.conv1d.weight, qkv, conv_state, parents)
    q, k, v = [
        t.reshape(B, W, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], -1),
            [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
            [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim],
        )
    ]

    # Match mlx_lm.models.qwen3_5.GatedDeltaNet exact Q/K scaling & RMS-L2 norm.
    inv_scale = float(gdn.head_k_dim) ** -0.5
    q = (inv_scale * inv_scale) * mx.fast.rms_norm(q, None, 1e-6)
    k = inv_scale * mx.fast.rms_norm(k, None, 1e-6)

    gdn_decline_reason: str | None = None
    if getattr(gdn, "training", False):
        gdn_decline_reason = "training"
    elif not _is_gpu_metal():
        gdn_decline_reason = "cpu"
    elif not gdn_tree_supported(
        num_heads=gdn.num_v_heads,
        num_k_heads=gdn.num_k_heads,
        dv=gdn.head_v_dim,
        dk=gdn.head_k_dim,
        num_nodes=W,
    ):
        gdn_decline_reason = (
            f"unsupported_shape_hv{gdn.num_v_heads}_hk{gdn.num_k_heads}"
            f"_dv{gdn.head_v_dim}_dk{gdn.head_k_dim}_w{W}"
        )
    if gdn_decline_reason is None:
        eff_force_simd = _effective_force_simd(force_simd, site="v3_gdn_tree")
        _count("gdn.v3_tree_verify")
        gated, decay, beta = gdn_tree_verify_gated(
            delta_state,
            q,
            k,
            v,
            a,
            b,
            z,
            gdn.A_log,
            gdn.dt_bias,
            gdn.norm.weight,
            parents,
            output_gate_type="silu",
            rms_norm_eps=float(getattr(gdn, "layer_norm_epsilon", 1e-6)),
            scale_q=False,
            split_k=split_k,
            force_simd=eff_force_simd,
        )
    else:
        _count("gdn.v3_fallback")
        fences.count_decline("v3_gdn_tree", gdn_decline_reason)
        if gdn_decline_reason != "training":
            logger.warning(
                "v3_gdn_tree verify declined (%s); falling back to Python recurrence",
                gdn_decline_reason,
            )
        decay, beta = gdn_compute_decay_beta(a, b, gdn.A_log, gdn.dt_bias)
        repeat = gdn.num_v_heads // gdn.num_k_heads
        q_exp = mx.repeat(q.astype(mx.float32), repeat, axis=2) if repeat > 1 else q.astype(mx.float32)
        k_exp = mx.repeat(k.astype(mx.float32), repeat, axis=2) if repeat > 1 else k.astype(mx.float32)
        v_f32 = v.astype(mx.float32)
        node_states: list[mx.array] = []
        node_outs: list[mx.array] = []
        for w_i in range(W):
            p = parents[w_i]
            s_prev = delta_state.astype(mx.float32) if p < 0 else node_states[p]
            s_dec = s_prev * decay[:, w_i, :, None, None]
            k_w = k_exp[:, w_i, :, None, :]
            kv_mem = (s_dec * k_w).sum(axis=-1)
            delta_w = (v_f32[:, w_i] - kv_mem) * beta[:, w_i, :, None]
            s_new = s_dec + delta_w[..., None] * k_w
            q_w = q_exp[:, w_i, :, None, :]
            y_w = (s_new * q_w).sum(axis=-1)
            node_states.append(s_new)
            node_outs.append(y_w)
        y_all = mx.stack(node_outs, axis=1)
        gated = gdn.norm(y_all.astype(z.dtype), z)

    out = gdn.out_proj(gated.reshape(B, W, -1))
    payload = {
        "qkv": qkv,
        "k": k,
        "v": v,
        "decay": decay,
        "beta": beta,
        "conv_state": conv_state,
        "delta_state": delta_state,
        "parent_idx": parents,
    }
    return out, payload


def _is_nested_accepted(accepted_row_ids: Any) -> bool:
    if isinstance(accepted_row_ids, mx.array):
        return accepted_row_ids.ndim == 2
    return (
        len(accepted_row_ids) > 0
        and isinstance(accepted_row_ids[0], (list, tuple, mx.array))
    )


def _normalize_per_slot_accepted(
    accepted_row_ids: Sequence[int] | Sequence[Sequence[int]] | mx.array,
    batch_size: int,
    width: int,
) -> list[list[int]]:
    """Normalize shared 1D or per-slot 2D ``accepted_row_ids`` to ``list[list[int]]`` of length ``B``."""

    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if isinstance(accepted_row_ids, mx.array):
        if accepted_row_ids.ndim == 1:
            valid = [int(x) for x in accepted_row_ids.tolist() if int(x) >= 0]
            per_slot = [list(valid) for _ in range(batch_size)]
        elif accepted_row_ids.ndim == 2:
            if int(accepted_row_ids.shape[0]) != batch_size:
                raise ValueError(
                    f"accepted_row_ids batch dim {int(accepted_row_ids.shape[0])} != B={batch_size}"
                )
            per_slot = [
                [int(x) for x in row if int(x) >= 0]
                for row in accepted_row_ids.tolist()
            ]
        else:
            raise ValueError(f"Expected 1D or 2D accepted_row_ids array, got ndim={accepted_row_ids.ndim}")
    elif _is_nested_accepted(accepted_row_ids):
        if len(accepted_row_ids) != batch_size:
            raise ValueError(
                f"accepted_row_ids batch length {len(accepted_row_ids)} != B={batch_size}"
            )
        per_slot = []
        for row in accepted_row_ids:
            items = row.reshape(-1).tolist() if isinstance(row, mx.array) else row
            per_slot.append([int(x) for x in items if int(x) >= 0])
    else:
        valid = [int(x) for x in accepted_row_ids if int(x) >= 0]
        per_slot = [list(valid) for _ in range(batch_size)]

    for slot_ids in per_slot:
        for idx in slot_ids:
            if idx >= width:
                raise IndexError(f"accepted_row_id {idx} out of bounds for tree width W={width}")
    return per_slot


def commit_gdn_tree_layer(
    gdn: Any,
    commit_payload: Mapping[str, Any],
    accepted_row_ids: Sequence[int] | Sequence[Sequence[int]] | mx.array,
    *,
    cache: Any | None = None,
    smode_ctx: V3SModeDenseContext | None = None,
    compress_committed_state: bool = False,
) -> tuple[mx.array, Any]:
    """Advance ``(conv_state, delta_state)`` strictly along ``accepted_row_ids``.

    Accepts either a shared 1D accepted-row list or per-slot ragged 2D lists
    of length ``B``. Zero writes from rejected branches; for any slot with zero
    accepted rows, returns that slot's pre-verify ``(conv_state, delta_state)``
    bit-identically.
    """

    from mtplx.kernels.v3_gdn_tree import gdn_commit_path, gdn_tree_supported

    qkv = commit_payload["qkv"]
    k = commit_payload["k"]
    v = commit_payload["v"]
    decay = commit_payload["decay"]
    beta = commit_payload["beta"]
    conv_pre = commit_payload["conv_state"]
    s_base = commit_payload["delta_state"]
    B, W = int(qkv.shape[0]), int(qkv.shape[1])

    per_slot_ids = _normalize_per_slot_accepted(accepted_row_ids, B, W)
    n_acc_per_slot = [len(ids) for ids in per_slot_ids]
    max_acc = max(n_acc_per_slot) if n_acc_per_slot else 0
    uniform_ids = (
        per_slot_ids[0]
        if B > 0 and all(ids == per_slot_ids[0] for ids in per_slot_ids)
        else None
    )

    if max_acc == 0:
        conv_tail = conv_pre
        s_out: Any = s_base
    else:
        keep_taps = gdn.conv_kernel_size - 1
        if uniform_ids is not None:
            idx_arr = mx.array(uniform_ids, dtype=mx.int32)
            sel_qkv = mx.take(qkv, idx_arr, axis=1)
            conv_stream = mx.concatenate([conv_pre, sel_qkv], axis=1)
            conv_tail = mx.contiguous(conv_stream[:, -keep_taps:, :])
        else:
            conv_parts: list[mx.array] = []
            for bi, slot_ids in enumerate(per_slot_ids):
                if not slot_ids:
                    conv_parts.append(conv_pre[bi : bi + 1])
                else:
                    idx_arr = mx.array(slot_ids, dtype=mx.int32)
                    sel_qkv = mx.take(qkv[bi : bi + 1], idx_arr, axis=1)
                    conv_stream = mx.concatenate([conv_pre[bi : bi + 1], sel_qkv], axis=1)
                    conv_parts.append(conv_stream[:, -keep_taps:, :])
            conv_tail = mx.contiguous(mx.concatenate(conv_parts, axis=0))

        commit_decline_reason: str | None = None
        if getattr(gdn, "training", False):
            commit_decline_reason = "training"
        elif not _is_gpu_metal():
            commit_decline_reason = "cpu"
        elif not gdn_tree_supported(
            num_heads=gdn.num_v_heads,
            num_k_heads=gdn.num_k_heads,
            dv=gdn.head_v_dim,
            dk=gdn.head_k_dim,
            num_nodes=W,
        ):
            commit_decline_reason = (
                f"unsupported_shape_hv{gdn.num_v_heads}_hk{gdn.num_k_heads}"
                f"_dv{gdn.head_v_dim}_dk{gdn.head_k_dim}_w{W}"
            )
        if commit_decline_reason is None:
            _count("gdn.v3_commit_path")
            acc_batch = [
                slot_ids + [-1] * (max_acc - len(slot_ids))
                for slot_ids in per_slot_ids
            ]
            s_out = gdn_commit_path(
                s_base,
                k,
                v,
                decay,
                beta,
                acc_batch,
                n_acc_per_slot,
            )
        else:
            _count("gdn.v3_fallback")
            fences.count_decline("v3_gdn_tree_commit", commit_decline_reason)
            if commit_decline_reason != "training":
                logger.warning(
                    "v3_gdn_tree commit declined (%s); falling back to Python recurrence",
                    commit_decline_reason,
                )
            repeat = gdn.num_v_heads // gdn.num_k_heads
            k_exp = mx.repeat(k.astype(mx.float32), repeat, axis=2) if repeat > 1 else k.astype(mx.float32)
            v_f32 = v.astype(mx.float32)
            if uniform_ids is not None:
                s_cur = s_base.astype(mx.float32)
                for row_id in uniform_ids:
                    s_dec = s_cur * decay[:, row_id, :, None, None]
                    k_w = k_exp[:, row_id, :, None, :]
                    kv_mem = (s_dec * k_w).sum(axis=-1)
                    delta_w = (v_f32[:, row_id] - kv_mem) * beta[:, row_id, :, None]
                    s_cur = s_dec + delta_w[..., None] * k_w
                s_out = s_cur
            else:
                s_parts: list[mx.array] = []
                for bi, slot_ids in enumerate(per_slot_ids):
                    s_cur = s_base[bi : bi + 1].astype(mx.float32)
                    for row_id in slot_ids:
                        s_dec = s_cur * decay[bi : bi + 1, row_id, :, None, None]
                        k_w = k_exp[bi : bi + 1, row_id, :, None, :]
                        kv_mem = (s_dec * k_w).sum(axis=-1)
                        delta_w = (v_f32[bi : bi + 1, row_id] - kv_mem) * beta[bi : bi + 1, row_id, :, None]
                        s_cur = s_dec + delta_w[..., None] * k_w
                    s_parts.append(s_cur)
                s_out = mx.concatenate(s_parts, axis=0)

    stored_state: Any = s_out
    if compress_committed_state and smode_ctx is not None and smode_ctx.active and smode_ctx.profile.gdn_state_bits > 0:
        stored_state = smode_ctx.compress_gdn_state(s_out)

    if cache is not None:
        cache[0] = conv_tail
        cache[1] = stored_state
        if max_acc > 0 and hasattr(cache, "advance") and len(set(n_acc_per_slot)) == 1:
            cache.advance(n_acc_per_slot[0])
    return conv_tail, stored_state


# ---------------------------------------------------------------------------
# 3. Pure-Metal v3_gqa_paged_attend (DIM_MAJOR_V, M5 Ultra split_kv, SIMD)
# ---------------------------------------------------------------------------


class V3PagedKvLayerState:
    """Pre-reserved ``DIM_MAJOR_V`` paged KV state for one full-attention layer.

    Zero mid-stream reallocations (tagged with ``BANK_SCHEMA_VERSION``),
    supports single-slot (``B=1``) and batched multi-slot (``B=1..16``) chain
    causal and arbitrary tree verify with exact prefix rollback or accepted-path
    compaction, and optional opt-in S-Mode ``TieredRotKVCache``.
    """

    def __init__(
        self,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_tokens: int = 4096,
        page_size: int = 64,
        dtype: Any = mx.bfloat16,
        layout: KvLayout = KvLayout.DIM_MAJOR_V,
        max_slots: int = 1,
        smode_ctx: V3SModeDenseContext | None = None,
    ) -> None:
        from mtplx.kernels.v3_gqa_paged_attend import PagedKvBank

        self.schema_version = BANK_SCHEMA_VERSION
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.page_size = int(page_size)
        self.layout = layout
        self.dtype = dtype
        self.max_slots = max(1, int(max_slots))
        pages_per_slot = max(2, (int(max_tokens) + self.page_size - 1) // self.page_size + 1)
        num_pages = pages_per_slot * self.max_slots
        self.bank = PagedKvBank(
            num_pages=num_pages,
            kv_heads=self.num_kv_heads,
            page_size=self.page_size,
            head_dim=self.head_dim,
            dtype=dtype,
            layout=layout,
            max_slots=self.max_slots,
        )
        for slot_id in range(self.max_slots):
            self.bank.reserve_slot(slot_id, int(max_tokens))
        self.smode_kv: Any | None = None
        if smode_ctx is not None and smode_ctx.active and self.max_slots == 1:
            self.smode_kv = smode_ctx.make_tiered_kv_cache(
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                page_size=self.page_size,
            )

    @property
    def offset(self) -> int:
        return int(self.bank._slot_lens.get(0, 0))

    def offset_for(self, slot_id: int = 0) -> int:
        return int(self.bank._slot_lens.get(int(slot_id), 0))

    def append_committed(self, k: mx.array, v: mx.array, *, slot_id: int = 0) -> int:
        sid = int(slot_id)
        new_len = self.bank.append(sid, k, v)
        if sid == 0 and self.smode_kv is not None:
            self.smode_kv.append(k[0], v[0])
        return new_len

    def trim_to(self, new_offset: int, *, slot_id: int = 0) -> None:
        sid = int(slot_id)
        target = max(0, min(int(new_offset), self.offset_for(sid)))
        self.bank._slot_lens[sid] = target

    def commit_tree_rows(
        self,
        base_offset: int,
        k_verify: mx.array,
        v_verify: mx.array,
        accepted_row_ids: Sequence[int],
        *,
        slot_id: int = 0,
    ) -> int:
        """Compact strictly ``accepted_row_ids`` from ``[1, Hkv, W, D]`` onto ``base_offset``."""

        if int(k_verify.shape[0]) != 1 or int(v_verify.shape[0]) != 1:
            raise ValueError(
                f"commit_tree_rows expects B=1 tensors, got k={tuple(k_verify.shape)} "
                f"v={tuple(v_verify.shape)}; use commit_batched_tree_rows for B>1"
            )
        w = int(k_verify.shape[2])
        valid_ids = [int(i) for i in accepted_row_ids if int(i) >= 0]
        for idx_i in valid_ids:
            if idx_i >= w:
                raise IndexError(f"accepted_row_id {idx_i} out of bounds for tree width W={w}")
        self.trim_to(base_offset, slot_id=slot_id)
        if not valid_ids:
            return self.offset_for(slot_id)
        idx = mx.array(valid_ids, dtype=mx.int32)
        k_acc = mx.take(k_verify, idx, axis=2)
        v_acc = mx.take(v_verify, idx, axis=2)
        return self.append_committed(k_acc, v_acc, slot_id=slot_id)

    def commit_batched_tree_rows(
        self,
        base_offsets: Sequence[int],
        k_verify: mx.array,
        v_verify: mx.array,
        accepted_row_ids: Sequence[int] | Sequence[Sequence[int]] | mx.array,
        *,
        slot_ids: Sequence[int] | None = None,
    ) -> list[int]:
        """Compact per-slot ``accepted_row_ids`` from ``[B, Hkv, W, D]`` onto each slot's base offset."""

        bsz = int(k_verify.shape[0])
        width = int(k_verify.shape[2])
        slots = [int(s) for s in slot_ids] if slot_ids is not None else list(range(bsz))
        if len(slots) != bsz:
            raise ValueError(f"slot_ids length {len(slots)} != batch size B={bsz}")
        if len(base_offsets) != bsz:
            raise ValueError(f"base_offsets length {len(base_offsets)} != batch size B={bsz}")
        per_slot_ids = _normalize_per_slot_accepted(accepted_row_ids, bsz, width)
        return [
            self.commit_tree_rows(
                int(base_offsets[bi]),
                k_verify[bi : bi + 1],
                v_verify[bi : bi + 1],
                per_slot_ids[bi],
                slot_id=sid,
            )
            for bi, sid in enumerate(slots)
        ]


def _rope_with_depths(
    rope: Any,
    tensor: mx.array,
    base_offset: int,
    node_depths: Sequence[int] | None,
) -> mx.array:
    """Apply ``rope`` sequentially for chains or per-node at ``base_offset + depth[w]`` for trees."""

    w = int(tensor.shape[2])
    if node_depths is None or all(int(node_depths[i]) == i for i in range(w)):
        return rope(tensor, offset=int(base_offset))
    parts = [
        rope(tensor[:, :, i : i + 1, :], offset=int(base_offset) + int(node_depths[i]))
        for i in range(w)
    ]
    return mx.concatenate(parts, axis=2)


def v3_paged_attention_layer(
    attn: Any,
    x: mx.array,
    layer_state: V3PagedKvLayerState,
    *,
    tree_mask: mx.array | None = None,
    node_depths: Sequence[int] | None = None,
    rope_delta: int | Sequence[int] = 0,
    split_kv: int | None = None,
    backend: str = "auto",
    model_family: str | None = "qwen3_5",
    commit_immediately: bool = False,
    slot_ids: Sequence[int] | None = None,
) -> tuple[mx.array, dict[str, Any]]:
    """Run full-attention forward on ``Qwen3NextAttention`` via ``v3_gqa_paged_attend``.

    Supports both single-slot (``B=1``) and batched multi-slot (``B=1..16``)
    decode/verify, preserves Law 1 image M-RoPE via ``rope_delta`` (added to
    each slot's offset), uses ``KvLayout.DIM_MAJOR_V`` with automatic M5 Ultra
    ``split_kv`` & portable M1-M4 SIMD backend selection, and leaves
    ``layer_state`` uncommitted when ``commit_immediately=False`` (so
    speculative tree commit writes ONLY accepted rows with zero rejected-branch
    bleed).
    """

    from mtplx.kernels import v3_gqa_paged_attend as v3_attn

    B, W, _ = (int(d) for d in x.shape)
    slots = [int(s) for s in slot_ids] if slot_ids is not None else list(range(B))
    if len(slots) != B:
        raise ValueError(f"slot_ids length {len(slots)} != batch size B={B}")
    for sid in slots:
        if sid < 0 or sid >= layer_state.max_slots:
            raise ValueError(
                f"slot_id {sid} out of range for V3PagedKvLayerState(max_slots={layer_state.max_slots})"
            )

    q_proj_output = attn.q_proj(x)
    queries, gate = mx.split(
        q_proj_output.reshape(B, W, attn.num_attention_heads, -1), 2, axis=-1
    )
    gate = gate.reshape(B, W, -1)

    keys = attn.k_proj(x)
    values = attn.v_proj(x)
    queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
    keys = attn.k_norm(keys.reshape(B, W, attn.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
    values = values.reshape(B, W, attn.num_key_value_heads, -1).transpose(0, 2, 1, 3)

    base_offsets = [layer_state.offset_for(sid) for sid in slots]
    base_offset = base_offsets[0]
    if isinstance(rope_delta, int):
        rope_deltas = [int(rope_delta)] * B
    else:
        rope_deltas = [int(d) for d in rope_delta]
        if len(rope_deltas) != B:
            raise ValueError(f"rope_delta length {len(rope_deltas)} != batch size B={B}")
    eff_rope_offsets = [base_offsets[bi] + rope_deltas[bi] for bi in range(B)]
    if any(d != 0 for d in rope_deltas):
        _count("vision.mrope_delta_applied")
    if B == 1 or len(set(eff_rope_offsets)) == 1:
        rope_offset = eff_rope_offsets[0]
        queries = _rope_with_depths(attn.rope, queries, rope_offset, node_depths)
        keys = _rope_with_depths(attn.rope, keys, rope_offset, node_depths)
    else:
        q_parts = [
            _rope_with_depths(attn.rope, queries[bi : bi + 1], eff_rope_offsets[bi], node_depths)
            for bi in range(B)
        ]
        k_parts = [
            _rope_with_depths(attn.rope, keys[bi : bi + 1], eff_rope_offsets[bi], node_depths)
            for bi in range(B)
        ]
        queries = mx.concatenate(q_parts, axis=0)
        keys = mx.concatenate(k_parts, axis=0)

    if (
        tree_mask is not None
        and B > 1
        and tree_mask.dtype != mx.bool_
        and tree_mask.ndim == 2
        and tuple(tree_mask.shape) == (1, W)
    ):
        tree_mask = mx.contiguous(mx.broadcast_to(tree_mask, (B, W)))

    # Temporarily stage the W verify rows into the pre-reserved paged pool, run
    # pure-Metal paged attention, then restore offsets unless commit_immediately=True.
    total_lens = [
        layer_state.bank.append(sid, keys[bi : bi + 1], values[bi : bi + 1])
        for bi, sid in enumerate(slots)
    ]
    total_len = max(total_lens)
    page_table, seq_lens = layer_state.bank.batch_metadata(slots)

    # Opt-in S-Mode tiered rotated KV route when active (B=1) and no tree mask is active.
    if B == 1 and layer_state.smode_kv is not None and tree_mask is None and commit_immediately:
        layer_state.smode_kv.append(keys[0], values[0])
        if layer_state.smode_kv.quant_len > 0:
            _count("attn.smode_tiered_rot_kv")
        else:
            _count("attn.smode_short_turn_bypass")
        smode_out = layer_state.smode_kv.attend(
            queries[0],
            softmax_scale=float(attn.scale),
            causal=True,
        )[None]
        out_proj = attn.o_proj(smode_out.transpose(0, 2, 1, 3).reshape(B, W, -1) * mx.sigmoid(gate))
        return out_proj, {
            "base_offset": base_offset,
            "base_offsets": base_offsets,
            "slot_ids": slots,
            "k_verify": keys,
            "v_verify": values,
            "route": "smode_tiered_rot_kv",
        }

    admitted, decline_reason = v3_attn.capability_fence(
        attn.num_attention_heads,
        attn.num_key_value_heads,
        attn.head_dim,
        W,
        queries.dtype,
        total_len,
        model_family=model_family,
    )
    if admitted and queries.dtype == mx.bfloat16 and not _chip_supports_bfloat():
        admitted = False
        decline_reason = "bfloat16_requires_apple9_use_fp16_sibling"
    if admitted and _is_gpu_metal():
        requested_backend = str(backend).strip().lower()
        resolved_backend = v3_attn.resolve_backend(backend)
        if requested_backend in ("nax", "mpp", "metal4") and resolved_backend != "nax":
            reason = "nax_unavailable_forced_simd"
            _count(f"attn.v3_paged_declined.{reason}")
            fences.count_decline("v3_gqa_paged_attend", reason)
            logger.warning(
                "v3_gqa_paged_attend: requested backend=%r while NAX is unavailable; routed to %r",
                backend,
                resolved_backend,
            )
        _count(f"attn.v3_paged_{layer_state.layout.wire_name}")
        _count(f"attn.v3_paged_{resolved_backend}")
        if B > 1:
            _count("attn.v3_paged_batched")
        attn_out = v3_attn.paged_gqa_attention(
            queries,
            layer_state.bank.k_pages,
            layer_state.bank.v_pages,
            page_table,
            seq_lens,
            scale=float(attn.scale),
            layout=layer_state.layout,
            tree_mask=tree_mask,
            split_kv=split_kv,
            backend=resolved_backend,
            model_family=model_family,
            max_seq_len_hint=total_len,
        )
        route_used = f"v3_gqa_paged_attend:{resolved_backend}:{layer_state.layout.wire_name}"
    else:
        reason = decline_reason or "cpu"
        _count(f"attn.v3_paged_declined.{reason}")
        fences.count_decline("v3_gqa_paged_attend", reason)
        logger.warning(
            "v3_gqa_paged_attend declined (%s); falling back to reference_paged_gqa_attention",
            reason,
        )
        attn_out = v3_attn.reference_paged_gqa_attention(
            queries,
            layer_state.bank.k_pages,
            layer_state.bank.v_pages,
            page_table,
            seq_lens,
            scale=float(attn.scale),
            layout=layer_state.layout,
            tree_mask=tree_mask,
        )
        route_used = f"reference_fallback:{reason}"

    if not commit_immediately:
        for sid, boff in zip(slots, base_offsets):
            layer_state.trim_to(boff, slot_id=sid)

    out_proj = attn.o_proj(attn_out.transpose(0, 2, 1, 3).reshape(B, W, -1) * mx.sigmoid(gate))
    payload = {
        "base_offset": base_offset,
        "base_offsets": base_offsets,
        "slot_ids": slots,
        "k_verify": keys,
        "v_verify": values,
        "route": route_used,
    }
    return out_proj, payload


# ---------------------------------------------------------------------------
# 4. Strict Law 2 Cell-Fenced v3_dense_mlp Wiring on Qwen3NextMLP
# ---------------------------------------------------------------------------


def _mlp_quant_spec(mlp: Any) -> tuple[int, int, int, int, Any, int, int] | None:
    """Extract ``(H, I, g_bits, g_gs, dtype, d_bits, d_gs)`` for a quantized affine dense MLP."""

    gate = getattr(mlp, "gate_proj", None)
    up = getattr(mlp, "up_proj", None)
    down = getattr(mlp, "down_proj", None)
    if not (
        isinstance(gate, nn.QuantizedLinear)
        and isinstance(up, nn.QuantizedLinear)
        and isinstance(down, nn.QuantizedLinear)
    ):
        return None
    for proj in (gate, up, down):
        if getattr(proj, "mode", "affine") != "affine":
            return None
        if getattr(proj, "scales", None) is None or getattr(proj, "biases", None) is None:
            return None
        if getattr(proj, "bias", None) is not None:
            return None
    g_bits, g_gs = int(gate.bits), int(gate.group_size)
    u_bits, u_gs = int(up.bits), int(up.group_size)
    d_bits, d_gs = int(down.bits), int(down.group_size)
    if (g_bits, g_gs) != (u_bits, u_gs):
        return None
    dtype = gate.scales.dtype
    if up.scales.dtype != dtype or down.scales.dtype != dtype:
        return None
    i_dim = int(gate.weight.shape[0])
    h_dim = int(down.weight.shape[0])
    return h_dim, i_dim, g_bits, g_gs, dtype, d_bits, d_gs


def _wrap_dense_mlp_cell_fenced(
    mlp: Any,
    *,
    min_rows: int = fences.V3_DENSE_MLP_MIN_ROWS,
    max_rows: int = fences.V3_DENSE_MLP_MAX_ROWS,
    smode_ctx: V3SModeDenseContext | None = None,
) -> bool:
    """Install strict Law 2 cell-fenced ``v3_dense_mlp`` dispatch on one ``Qwen3NextMLP``.

    - ``M == 1``: strictly preserves stock MLX (ZERO decode regression!).
    - ``1 < M < min_rows``: strictly preserves stock MLX.
    - ``min_rows <= M <= max_rows`` (default ``4..8``): dispatches pure-Metal
      ``v3_dense_mlp.dense_mlp_forward(..., mode="gemv")``.
    - ``M > max_rows``: strictly preserves stock MLX NAX QMM on prefill (or
      opt-in S-Mode prefill-only W4A8 when armed).
    """

    if getattr(mlp, "_mtplx_v3_dense_mlp_wrapped", False):
        return True
    spec = _mlp_quant_spec(mlp)
    if spec is None:
        _count("mlp.v3_declined.not_quantized_affine")
        return False

    h_dim, i_dim, g_bits, g_gs, w_dtype, d_bits, d_gs = spec
    if w_dtype == mx.bfloat16 and not _chip_supports_bfloat():
        reason = "bfloat16_requires_apple9_use_fp16_sibling"
        _count(f"mlp.v3_declined.{reason}")
        fences.count_decline("v3_dense_mlp", reason)
        logger.warning(
            "v3_dense_mlp declined (%s); preserving stock MLP on non-Apple9 hardware",
            reason,
        )
        return False
    ok_g, why_g = fences.v3_dense_mlp_admitted(
        min_rows, h_dim, i_dim, bits=g_bits, group_size=g_gs, dtype=w_dtype,
        min_rows=min_rows, max_rows=max_rows, record_decline=False,
    )
    ok_d, why_d = fences.v3_dense_mlp_admitted(
        min_rows, i_dim, h_dim, bits=d_bits, group_size=d_gs, dtype=w_dtype,
        min_rows=min_rows, max_rows=max_rows, record_decline=False,
    )
    if not (ok_g and ok_d):
        _count(f"mlp.v3_declined.{why_g or why_d or 'fence'}")
        return False

    orig_cls = mlp.__class__

    class _V3CellFencedDenseMLP(orig_cls):  # type: ignore[misc, valid-type]
        def __call__(self, x: mx.array) -> mx.array:
            m_rows = int(x.size // int(x.shape[-1])) if x.ndim >= 2 else 1
            if m_rows == 1:
                _count("mlp.stock_m1_preserved")
                return super().__call__(x)
            if m_rows < min_rows:
                _count("mlp.stock_small_m_preserved")
                return super().__call__(x)
            if m_rows > max_rows:
                # Prefill range: opt-in S-Mode prefill W4A8 if active, else stock NAX QMM.
                if (
                    smode_ctx is not None
                    and smode_ctx.active
                    and smode_ctx.profile is not None
                    and smode_ctx.profile.prefill_w4a8_enabled
                    and m_rows >= smode_ctx.profile.prefill_w4a8_min_prompt_len
                    and _is_gpu_metal()
                ):
                    from mlx_lm.models.activations import swiglu

                    g_out = smode_ctx.maybe_prefill_w4a8_linear(
                        x, self.gate_proj, phase="prefill", request_prompt_len=m_rows
                    )
                    u_out = smode_ctx.maybe_prefill_w4a8_linear(
                        x, self.up_proj, phase="prefill", request_prompt_len=m_rows
                    )
                    if g_out is not None and u_out is not None:
                        h_mid = swiglu(g_out, u_out)
                        d_out = smode_ctx.maybe_prefill_w4a8_linear(
                            h_mid, self.down_proj, phase="prefill", request_prompt_len=m_rows
                        )
                        if d_out is not None:
                            return d_out
                _count("mlp.stock_wide_m_preserved")
                return super().__call__(x)
            if x.dtype == w_dtype and _is_gpu_metal():
                from mtplx.kernels.v3_dense_mlp import dense_mlp_forward

                _count("mlp.v3_dense_verify")
                return dense_mlp_forward(
                    x,
                    self.gate_proj,
                    self.up_proj,
                    self.down_proj,
                    residual=None,
                    mode="gemv",
                )
            _count("mlp.v3_declined.runtime_dtype_or_cpu")
            fences.count_decline("v3_dense_mlp", "runtime_dtype_or_cpu")
            logger.warning(
                "v3_dense_mlp declined at M=%d (x.dtype=%s, weight=%s, gpu=%s); falling back to stock MLP",
                m_rows,
                x.dtype,
                w_dtype,
                _is_gpu_metal(),
            )
            return super().__call__(x)

    _V3CellFencedDenseMLP.__name__ = orig_cls.__name__
    _V3CellFencedDenseMLP.__qualname__ = orig_cls.__qualname__
    object.__setattr__(mlp, "_mtplx_v3_dense_mlp_orig_cls", orig_cls)
    object.__setattr__(mlp, "_mtplx_v3_dense_mlp_wrapped", True)
    object.__setattr__(mlp, "_mtplx_v3_dense_mlp_bounds", (int(min_rows), int(max_rows)))
    mlp.__class__ = _V3CellFencedDenseMLP
    return True


def _unwrap_dense_mlp(mlp: Any) -> bool:
    if not getattr(mlp, "_mtplx_v3_dense_mlp_wrapped", False):
        return False
    orig_cls = getattr(mlp, "_mtplx_v3_dense_mlp_orig_cls", None)
    if orig_cls is not None:
        mlp.__class__ = orig_cls
    for attr in ("_mtplx_v3_dense_mlp_orig_cls", "_mtplx_v3_dense_mlp_wrapped", "_mtplx_v3_dense_mlp_bounds"):
        if hasattr(mlp, attr):
            try:
                delattr(mlp, attr)
            except Exception as exc:
                _count("mlp.v3_unwrap_delattr_error")
                fences.count_decline("v3_dense_wiring", f"unwrap_delattr:{type(exc).__name__}")
                logger.warning(
                    "v3_dense_wiring: failed deleting %s during MLP unwrap (%s: %s)",
                    attr,
                    type(exc).__name__,
                    exc,
                )
    return True


# ---------------------------------------------------------------------------
# 5. Model-Wide Install / Uninstall / Full Tree Verify + Commit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V3DenseWiringReport:
    """Install receipt returned by ``install_v3_dense_wiring``."""

    family: str
    compute_mode: str
    smode_active: bool
    gdn_layers_wired: int
    attn_layers_wired: int
    mlp_layers_wired: int
    mlp_cell_fence: tuple[int, int]
    route_plan: fences.V3RoutePlan | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "compute_mode": self.compute_mode,
            "smode_active": self.smode_active,
            "gdn_layers_wired": self.gdn_layers_wired,
            "attn_layers_wired": self.attn_layers_wired,
            "mlp_layers_wired": self.mlp_layers_wired,
            "mlp_cell_fence": list(self.mlp_cell_fence),
            "vision_fast_lane_admitted": fences.vision_fast_lane_family_admitted(self.family),
            "route_plan": self.route_plan.report() if self.route_plan is not None else None,
            "route_counts": v3_dense_route_counts(),
        }


def install_v3_dense_wiring(
    model_or_runtime: Any,
    *,
    config: Mapping[str, Any] | None = None,
    compute_mode: ComputeMode | str | None = ComputeMode.LOSSLESS,
    mlp_min_rows: int = fences.V3_DENSE_MLP_MIN_ROWS,
    mlp_max_rows: int = fences.V3_DENSE_MLP_MAX_ROWS,
    wire_mlp_live: bool = True,
) -> V3DenseWiringReport:
    """Wire V3 pure-Metal kernels & opt-in S-Mode hooks onto a loaded Qwen 4B/9B/27B trunk.

    Zero S-Mode GPU module imports and zero GPU allocations when
    ``compute_mode == ComputeMode.LOSSLESS``.
    """

    model, text_model, layers = _unwrap_text_inner(model_or_runtime)
    mode = parse_compute_mode(compute_mode)
    existing = getattr(model, "_mtplx_v3_dense_wiring", None)
    if (
        isinstance(existing, V3DenseWiringReport)
        and config is None
        and existing.compute_mode == mode.wire_name
        and existing.mlp_cell_fence == (int(mlp_min_rows), int(mlp_max_rows))
        and (not wire_mlp_live or existing.mlp_layers_wired > 0 or not any(
            getattr(layer, "mlp", None) is not None and not hasattr(getattr(layer, "mlp", None), "switch_mlp")
            for layer in layers
        ))
    ):
        if model_or_runtime is not model:
            object.__setattr__(model_or_runtime, "_mtplx_v3_dense_wiring", existing)
            existing_sm = getattr(model, "_mtplx_v3_smode_ctx", None)
            if existing_sm is not None:
                object.__setattr__(model_or_runtime, "_mtplx_v3_smode_ctx", existing_sm)
        return existing

    cfg = _config_from_model(model_or_runtime, explicit_config=config)
    try:
        plan = fences.v3_plan(cfg, compute_mode=mode.wire_name)
    except (KeyError, ValueError, TypeError) as exc:
        reason = f"plan_error:{type(exc).__name__}"
        _count(f"wiring.v3_plan_declined.{type(exc).__name__}")
        fences.count_decline("v3_dense_wiring", reason)
        logger.warning(
            "v3_dense_wiring: fences.v3_plan failed (%s: %s); continuing without route plan",
            type(exc).__name__,
            exc,
        )
        plan = None

    resolved_family = (
        plan.family
        if plan is not None
        else (fences.v3_family_of(cfg) or str(cfg.get("model_type") or "qwen3_5"))
    )

    gdn_layers = [layer for layer in layers if getattr(layer, "is_linear", False) and hasattr(layer, "linear_attn")]
    attn_layers = [layer for layer in layers if not getattr(layer, "is_linear", False) and hasattr(layer, "self_attn")]

    vision_fp16 = bool(plan is not None and plan.float_type == "float16")
    smode_ctx = V3SModeDenseContext(
        mode,
        model_type=str(resolved_family),
        num_recurrent_layers=len(gdn_layers),
        vision_is_fp16_sibling=vision_fp16,
    )

    gdn_wired = 0
    for layer in gdn_layers:
        gdn = layer.linear_attn
        object.__setattr__(
            gdn,
            "v3_verify_tree",
            lambda inputs, *, _gdn=gdn, _sm=smode_ctx, **kw: verify_gdn_tree_layer(
                _gdn, inputs, smode_ctx=_sm, **kw
            ),
        )
        object.__setattr__(
            gdn,
            "v3_commit_tree_path",
            lambda payload, accepted_row_ids, *, _gdn=gdn, _sm=smode_ctx, **kw: commit_gdn_tree_layer(
                _gdn, payload, accepted_row_ids, smode_ctx=_sm, **kw
            ),
        )
        object.__setattr__(gdn, "_mtplx_v3_gdn_tree_wired", True)
        gdn_wired += 1

    attn_wired = 0
    for layer in attn_layers:
        attn = layer.self_attn
        object.__setattr__(
            attn,
            "v3_paged_attend",
            lambda x, layer_state, *, _attn=attn, _fam=resolved_family, **kw: v3_paged_attention_layer(
                _attn, x, layer_state, model_family=kw.pop("model_family", _fam), **kw
            ),
        )
        object.__setattr__(attn, "_mtplx_v3_paged_attn_wired", True)
        attn_wired += 1

    mlp_wired = 0
    if wire_mlp_live:
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is None or hasattr(mlp, "switch_mlp"):
                continue
            if _wrap_dense_mlp_cell_fenced(
                mlp,
                min_rows=int(mlp_min_rows),
                max_rows=int(mlp_max_rows),
                smode_ctx=smode_ctx,
            ):
                mlp_wired += 1
                # On 4B/9B packs where legacy Class-A ``dense_mlp`` hooks
                # ``layer._mtplx_dense_mlp.output(mlp, h, x)``, keep M=1..3 on
                # Class-A ``dense_mlp`` and route 4<=M<=8 through V3 pure-Metal
                # ``dense_mlp_forward(..., residual=h, mode="gemv")``.
                legacy_helper = getattr(layer, "_mtplx_dense_mlp", None)
                if legacy_helper is not None and not getattr(
                    legacy_helper, "_mtplx_v3_output_wrapped", False
                ):
                    orig_output = legacy_helper.output
                    spec = _mlp_quant_spec(mlp)
                    w_dtype = spec[4] if spec is not None else None

                    def _v3_helper_output(
                        helper_mlp,
                        h,
                        x,
                        *,
                        draft: bool = False,
                        attention_rows: int = 0,
                        _orig=orig_output,
                        _min=int(mlp_min_rows),
                        _max=int(mlp_max_rows),
                        _w_dtype=w_dtype,
                    ):
                        m_rows = int(x.size // int(x.shape[-1])) if x.ndim >= 2 else 1
                        if m_rows == 1:
                            _count("mlp.stock_m1_preserved")
                            return _orig(helper_mlp, h, x, draft=draft, attention_rows=attention_rows)
                        if m_rows < _min:
                            _count("mlp.stock_small_m_preserved")
                            return _orig(helper_mlp, h, x, draft=draft, attention_rows=attention_rows)
                        if m_rows > _max:
                            _count("mlp.stock_wide_m_preserved")
                            return _orig(helper_mlp, h, x, draft=draft, attention_rows=attention_rows)
                        if (
                            _w_dtype is not None
                            and x.dtype == _w_dtype
                            and h.dtype == _w_dtype
                            and h.shape == x.shape
                            and _is_gpu_metal()
                        ):
                            from mtplx.kernels.v3_dense_mlp import dense_mlp_forward

                            _count("mlp.v3_dense_verify")
                            return dense_mlp_forward(
                                x,
                                helper_mlp.gate_proj,
                                helper_mlp.up_proj,
                                helper_mlp.down_proj,
                                residual=h,
                                mode="gemv",
                            )
                        _count("mlp.v3_declined.legacy_helper_runtime_mismatch")
                        fences.count_decline("v3_dense_mlp", "legacy_helper_runtime_mismatch")
                        logger.warning(
                            "v3_dense_mlp legacy helper declined at M=%d (x.dtype=%s, h.dtype=%s, weight=%s, gpu=%s); keeping Class-A output",
                            m_rows,
                            x.dtype,
                            h.dtype,
                            _w_dtype,
                            _is_gpu_metal(),
                        )
                        return _orig(helper_mlp, h, x, draft=draft, attention_rows=attention_rows)

                    object.__setattr__(legacy_helper, "_mtplx_v3_orig_output", orig_output)
                    object.__setattr__(legacy_helper, "_mtplx_v3_output_wrapped", True)
                    object.__setattr__(legacy_helper, "output", _v3_helper_output)

    report = V3DenseWiringReport(
        family=resolved_family,
        compute_mode=mode.wire_name,
        smode_active=smode_ctx.active,
        gdn_layers_wired=gdn_wired,
        attn_layers_wired=attn_wired,
        mlp_layers_wired=mlp_wired,
        mlp_cell_fence=(int(mlp_min_rows), int(mlp_max_rows)),
        route_plan=plan,
    )
    object.__setattr__(model, "_mtplx_v3_dense_wiring", report)
    object.__setattr__(model, "_mtplx_v3_smode_ctx", smode_ctx)
    if model_or_runtime is not model:
        object.__setattr__(model_or_runtime, "_mtplx_v3_dense_wiring", report)
        object.__setattr__(model_or_runtime, "_mtplx_v3_smode_ctx", smode_ctx)
    return report


def uninstall_v3_dense_wiring(model_or_runtime: Any) -> int:
    """Restore wrapped dense MLP classes and remove V3 hooks cleanly."""

    model, _text_model, layers = _unwrap_text_inner(model_or_runtime)
    unwrapped = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and _unwrap_dense_mlp(mlp):
            unwrapped += 1
        legacy_helper = getattr(layer, "_mtplx_dense_mlp", None)
        if legacy_helper is not None and getattr(legacy_helper, "_mtplx_v3_output_wrapped", False):
            orig_out = getattr(legacy_helper, "_mtplx_v3_orig_output", None)
            if orig_out is not None:
                object.__setattr__(legacy_helper, "output", orig_out)
            for attr in ("_mtplx_v3_orig_output", "_mtplx_v3_output_wrapped"):
                if hasattr(legacy_helper, attr):
                    delattr(legacy_helper, attr)
        gdn = getattr(layer, "linear_attn", None)
        if gdn is not None:
            for attr in ("v3_verify_tree", "v3_commit_tree_path", "_mtplx_v3_gdn_tree_wired"):
                if hasattr(gdn, attr):
                    delattr(gdn, attr)
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            for attr in ("v3_paged_attend", "_mtplx_v3_paged_attn_wired"):
                if hasattr(attn, attr):
                    delattr(attn, attr)
    for obj in (model, model_or_runtime):
        for attr in ("_mtplx_v3_dense_wiring", "_mtplx_v3_smode_ctx"):
            if hasattr(obj, attr):
                try:
                    delattr(obj, attr)
                except Exception as exc:
                    _count("wiring.v3_uninstall_delattr_error")
                    fences.count_decline("v3_dense_wiring", f"uninstall_delattr:{type(exc).__name__}")
                    logger.warning(
                        "v3_dense_wiring: failed deleting %s during uninstall (%s: %s)",
                        attr,
                        type(exc).__name__,
                        exc,
                    )
    return unwrapped


def v3_wiring_receipt(model_or_runtime: Any) -> dict[str, Any]:
    """Return full V3 wiring receipt including route plan, fences, and live counters."""

    report = getattr(model_or_runtime, "_mtplx_v3_dense_wiring", None)
    if report is None:
        model = getattr(model_or_runtime, "model", model_or_runtime)
        report = getattr(model, "_mtplx_v3_dense_wiring", None)
    if report is None:
        return {"installed": False, "route_counts": v3_dense_route_counts()}
    data = report.to_dict()
    data["installed"] = True
    return data


def _build_ancestor_tree_mask_and_depths(
    parent_idx: Sequence[int],
    *,
    batch_size: int = 1,
) -> tuple[mx.array, list[int]]:
    """Convert ``parent_idx[W]`` (``-1`` for root) into ``(uint32[B, W] mask, depths[W])``."""

    bsz = max(1, int(batch_size))
    w = len(parent_idx)
    masks: list[int] = []
    depths: list[int] = []
    for node in range(w):
        bits = 0
        depth = 0
        cur = node
        while cur >= 0:
            bits |= 1 << cur
            parent = int(parent_idx[cur])
            if parent >= 0:
                depth += 1
            cur = parent
        masks.append(bits)
        depths.append(depth)
    return mx.array([masks for _ in range(bsz)], dtype=mx.uint32), depths


def v3_tree_verify_and_commit(
    model_or_runtime: Any,
    input_ids: mx.array,
    layer_caches: Sequence[Any],
    *,
    parent_idx: Sequence[int] | None = None,
    accepted_row_ids: Sequence[int] | Sequence[Sequence[int]] | mx.array | None = None,
    rope_delta: int | Sequence[int] = 0,
    split_kv: int | None = None,
    split_k_gdn: int | None = None,
    force_simd: bool | None = None,
    paged_backend: str = "auto",
    slot_ids: Sequence[int] | None = None,
) -> tuple[mx.array, dict[str, Any]]:
    """Run a full pure-Metal V3 tree/chain verify + exact zero-bleed commit across all layers.

    Supports both single-slot (``B=1``) and batched multi-slot (``B >= 2``)
    verify and ragged per-slot commit using:
      - ``v3_gdn_tree`` on every linear-attention layer
      - ``v3_gqa_paged_attend`` (``DIM_MAJOR_V``) on every full-attention layer
        holding a :class:`V3PagedKvLayerState`
      - cell-fenced ``v3_dense_mlp`` (``4 <= M <= 8``) on every dense MLP layer

    When ``accepted_row_ids`` is provided (shared 1D or per-slot 2D), commits
    strictly those row indices across both GDN states and every slot's paged KV
    bank with zero rejected-branch or cross-slot bleed.
    """

    model, text_model, layers = _unwrap_text_inner(model_or_runtime)
    inner = getattr(text_model, "model", text_model)
    smode_ctx: V3SModeDenseContext | None = getattr(model, "_mtplx_v3_smode_ctx", None)
    installed_report = getattr(model, "_mtplx_v3_dense_wiring", None)
    model_family = (
        installed_report.family
        if isinstance(installed_report, V3DenseWiringReport)
        else "qwen3_5"
    )

    ids = input_ids if input_ids.ndim == 2 else input_ids.reshape(1, -1)
    B, W = int(ids.shape[0]), int(ids.shape[1])
    resolved_slots = [int(s) for s in slot_ids] if slot_ids is not None else list(range(B))
    if len(resolved_slots) != B:
        raise ValueError(f"slot_ids length {len(resolved_slots)} != batch size B={B}")
    parents = [w - 1 for w in range(W)] if parent_idx is None else [int(x) for x in parent_idx]
    is_chain = all(parents[i] == i - 1 for i in range(W))
    if is_chain:
        tree_mask, node_depths = None, None
    else:
        tree_mask, node_depths = _build_ancestor_tree_mask_and_depths(parents, batch_size=B)

    hidden = inner.embed_tokens(ids)
    gdn_payloads: list[tuple[int, Any, dict[str, Any]]] = []
    attn_payloads: list[tuple[int, V3PagedKvLayerState, dict[str, Any]]] = []

    for idx, (layer, lcache) in enumerate(zip(layers, layer_caches)):
        normed = layer.input_layernorm(hidden)
        if getattr(layer, "is_linear", False):
            r, payload = verify_gdn_tree_layer(
                layer.linear_attn,
                normed,
                parent_idx=parents,
                cache=lcache,
                split_k=split_k_gdn,
                force_simd=force_simd,
                smode_ctx=smode_ctx,
            )
            gdn_payloads.append((idx, lcache, payload))
        elif isinstance(lcache, V3PagedKvLayerState):
            r, payload = v3_paged_attention_layer(
                layer.self_attn,
                normed,
                lcache,
                tree_mask=tree_mask,
                node_depths=node_depths,
                rope_delta=rope_delta,
                split_kv=split_kv,
                backend=paged_backend,
                model_family=model_family,
                commit_immediately=False,
                slot_ids=resolved_slots,
            )
            attn_payloads.append((idx, lcache, payload))
        else:
            r = layer.self_attn(normed, mask="causal" if W > 1 else None, cache=lcache)
        h = hidden + r
        hidden = h + layer.mlp(layer.post_attention_layernorm(h))

    post_norm = inner.norm(hidden)
    args = getattr(text_model, "args", None)
    if getattr(args, "tie_word_embeddings", False):
        logits = inner.embed_tokens.as_linear(post_norm)
    else:
        logits = text_model.lm_head(post_norm)

    accepted_out: Any = None
    if accepted_row_ids is not None:
        per_slot_accepted = _normalize_per_slot_accepted(accepted_row_ids, B, W)
        for idx, lcache, payload in gdn_payloads:
            commit_gdn_tree_layer(
                layers[idx].linear_attn,
                payload,
                per_slot_accepted,
                cache=lcache,
                smode_ctx=smode_ctx,
            )
        for _idx, lstate, payload in attn_payloads:
            lstate.commit_batched_tree_rows(
                payload["base_offsets"],
                payload["k_verify"],
                payload["v_verify"],
                per_slot_accepted,
                slot_ids=payload["slot_ids"],
            )
        accepted_out = (
            list(per_slot_accepted[0])
            if B == 1 and not _is_nested_accepted(accepted_row_ids)
            else per_slot_accepted
        )

    return logits, {
        "batch_size": B,
        "slot_ids": resolved_slots,
        "width": W,
        "is_chain": is_chain,
        "gdn_layers_verified": len(gdn_payloads),
        "paged_attn_layers_verified": len(attn_payloads),
        "committed": accepted_row_ids is not None,
        "accepted_rows": accepted_out,
        "route_counts": v3_dense_route_counts(),
    }
