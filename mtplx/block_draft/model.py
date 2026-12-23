"""Clean-room MTPLX block drafter: one forward pass proposes a block or tree of tokens.

The block is the last committed token (the anchor) followed by mask tokens.
Every drafter layer attends over two things: the conversation as seen through
the target's tapped hidden states (projected once per committed position and
kept in a ``ContextRing``), and the block's own rows. The final rows go
through the target's LM head; a proposal head turns them into a transition
table consumable by both chain sampling and the V3 tree verifier (C2/C4).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from .quantize import (
    drafter_quantization_info,
    prepare_prequantized_drafter,
    quantize_block_drafter,
    resolve_quant_bits,
)
from .spec import BlockDrafterSpec, DrafterSpecError, ProposalHead, load_spec, spec_from_config

_F32_TINY = float(np.finfo(np.float32).tiny)


@dataclass(frozen=True)
class BlockProposal:
    """What the drafter hands the chain sampler for one block.

    ``transitions[j, s, c]`` is the logit of ``candidates[j, c]`` at proposal
    row ``j`` when the token chosen at row ``j - 1`` was ``candidates[j - 1,
    s]`` (row 0 follows the anchor, so its senders are all the anchor).
    """

    candidates: np.ndarray  # [rows, K] token ids
    transitions: np.ndarray  # [rows, K, K] float32 logits
    #: Whether the request's nucleus filter shapes each row's distribution.
    nucleus: bool
    vocab_size: int


class TargetHead:
    """The target's embedding table and LM head, as the drafter borrows them."""

    def __init__(self, text_model: nn.Module):
        inner = text_model.model
        self._embed = inner.embed_tokens
        tied = bool(getattr(getattr(text_model, "args", None), "tie_word_embeddings", False))
        self._head = inner.embed_tokens if tied else text_model.lm_head
        self._tied = tied

    def embed(self, token_ids: mx.array) -> mx.array:
        return self._embed(token_ids)

    @staticmethod
    def _head_stream_dtype(head: Any, fallback: mx.Dtype) -> mx.Dtype:
        for attr in ("scales", "hot_scales", "weight", "hot_weight"):
            arr = getattr(head, attr, None)
            if isinstance(arr, mx.array) and arr.dtype in (mx.float16, mx.bfloat16):
                return arr.dtype
        return fallback

    def logits(self, rows: mx.array) -> mx.array:
        target_dt = self._head_stream_dtype(self._head, rows.dtype)
        rows_in = rows if rows.dtype == target_dt else rows.astype(target_dt)
        return self._head.as_linear(rows_in) if self._tied else self._head(rows_in)

    @staticmethod
    def _split_head_rows(head: Any, token_ids: mx.array) -> mx.array:
        """Gather and dequantize unrotated canonical rows from a ``SplitPrecisionLMHead``."""

        from mtplx.quant_hadamard import fwht_block, inverse_sign_mode

        spec = head.spec
        tids = token_ids if isinstance(token_ids, mx.array) else mx.array(token_ids, dtype=mx.uint32)
        orig_shape = tuple(tids.shape)
        if tids.size == 0:
            return mx.zeros((*orig_shape, int(spec.hidden_size)), dtype=mx.float32)

        inv_mode = inverse_sign_mode(spec.sign_mode)
        use_metal = bool(getattr(head, "use_metal_fwht", False))
        slots = head.row_positions[tids.reshape(-1).astype(mx.uint32)]

        def _band(
            idx: mx.array,
            weight: mx.array,
            scales: mx.array,
            biases: mx.array | None,
            *,
            group_size: int,
            bits: int,
            block_size: int,
            signs: mx.array | None,
        ) -> mx.array:
            dense = mx.dequantize(
                weight[idx],
                scales[idx],
                None if biases is None else biases[idx],
                group_size=group_size,
                bits=bits,
                mode="affine",
            ).astype(mx.float32)
            if block_size > 0:
                dense = fwht_block(
                    dense,
                    block_size,
                    signs,
                    sign_mode=inv_mode,
                    use_metal=use_metal,
                )
            return dense

        hot_biases = getattr(head, "hot_biases", None)
        cold_biases = getattr(head, "cold_biases", None)
        hot_signs = getattr(head, "hot_signs", None)
        cold_signs = getattr(head, "cold_signs", None)

        if int(spec.hot_count) == 0:
            out = _band(
                slots,
                head.cold_weight,
                head.cold_scales,
                cold_biases,
                group_size=spec.cold_group_size,
                bits=spec.cold_bits,
                block_size=spec.cold_block_size,
                signs=cold_signs,
            )
            return out.reshape(*orig_shape, int(spec.hidden_size))
        if int(spec.cold_count) == 0:
            out = _band(
                slots,
                head.hot_weight,
                head.hot_scales,
                hot_biases,
                group_size=spec.hot_group_size,
                bits=spec.hot_bits,
                block_size=spec.hot_block_size,
                signs=hot_signs,
            )
            return out.reshape(*orig_shape, int(spec.hidden_size))

        is_hot = slots < int(spec.hot_count)
        zeros = mx.zeros_like(slots)
        safe_hot = mx.where(is_hot, slots, zeros)
        safe_cold = mx.where(is_hot, zeros, slots - int(spec.hot_count))
        wh = _band(
            safe_hot,
            head.hot_weight,
            head.hot_scales,
            hot_biases,
            group_size=spec.hot_group_size,
            bits=spec.hot_bits,
            block_size=spec.hot_block_size,
            signs=hot_signs,
        )
        wc = _band(
            safe_cold,
            head.cold_weight,
            head.cold_scales,
            cold_biases,
            group_size=spec.cold_group_size,
            bits=spec.cold_bits,
            block_size=spec.cold_block_size,
            signs=cold_signs,
        )
        return mx.where(is_hot[:, None], wh, wc).reshape(*orig_shape, int(spec.hidden_size))

    def rows(self, token_ids: mx.array) -> mx.array:
        """Dense head rows for ``token_ids`` (any shape), in float32."""

        head = self._head
        if (
            hasattr(head, "hot_weight")
            and hasattr(head, "cold_weight")
            and hasattr(head, "row_positions")
        ):
            return self._split_head_rows(head, token_ids)
        if hasattr(head, "scales"):
            dense = mx.dequantize(
                head.weight[token_ids],
                head.scales[token_ids],
                None if getattr(head, "biases", None) is None else head.biases[token_ids],
                group_size=head.group_size,
                bits=head.bits,
                mode=getattr(head, "mode", "affine"),
            )
            if hasattr(head, "hadamard_in_signs"):
                from mtplx.quant_hadamard import fwht_block, inverse_sign_mode

                dense = fwht_block(
                    dense.astype(mx.float32),
                    int(getattr(head, "block_size", 32) or 32),
                    head["hadamard_in_signs"],
                    sign_mode=inverse_sign_mode(str(getattr(head, "sign_mode", "sandwich"))),
                    use_metal=bool(getattr(head, "use_metal", True)),
                )
        else:
            dense = head.weight[token_ids]
        return dense.astype(mx.float32)

    def pinned_arrays(self) -> list[mx.array]:
        """Read-only parameter arrays owned by the borrowed embedding and LM head."""

        arrays: list[mx.array] = []
        seen: set[int] = set()
        for mod in (self._embed, self._head):
            if mod is None or not hasattr(mod, "parameters"):
                continue
            for _name, value in tree_flatten(mod.parameters()):
                if isinstance(value, mx.array) and id(value) not in seen:
                    seen.add(id(value))
                    arrays.append(value)
        return arrays


class ContextRing:
    """The drafter's view of one conversation: per-layer context keys and values.

    Holds the last ``capacity`` committed positions (all of them for a drafter
    with an unbounded layer). Keys are stored after their norm and rotary
    embedding, at their absolute positions.
    """

    def __init__(self, num_layers: int, capacity: int | None):
        self.capacity = capacity
        self.start = 0  # absolute position of the first held row
        self.end = 0  # one past the last committed position
        self.keys: list[mx.array | None] = [None] * num_layers
        self.values: list[mx.array | None] = [None] * num_layers

    def append(self, keys: list[mx.array], values: list[mx.array], position: int) -> None:
        if position != self.end and self.keys[0] is not None:
            raise ValueError(f"context ring holds positions up to {self.end}, got rows at {position}")
        if self.keys[0] is None:
            self.start = position
        for layer, (k, v) in enumerate(zip(keys, values)):
            old_k, old_v = self.keys[layer], self.values[layer]
            self.keys[layer] = k if old_k is None else mx.concatenate([old_k, k], axis=2)
            self.values[layer] = v if old_v is None else mx.concatenate([old_v, v], axis=2)
        self.end = position + int(keys[0].shape[2])
        self._trim()

    def _trim(self) -> None:
        held = self.end - self.start
        if self.capacity is None or held <= self.capacity:
            return
        drop = held - self.capacity
        self.keys = [k[:, :, drop:, :] for k in self.keys]
        self.values = [v[:, :, drop:, :] for v in self.values]
        self.start += drop


class _ContextAttention(nn.Module):
    def __init__(self, spec: BlockDrafterSpec, *, use_rope: bool = True):
        super().__init__()
        width, heads, kv_heads, head_dim = spec.hidden_size, spec.num_heads, spec.num_kv_heads, spec.head_dim
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.rope_base = spec.rope_theta
        self.use_rope = bool(use_rope)
        self.q_proj = nn.Linear(width, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(width, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(width, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, width, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=spec.rms_norm_eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=spec.rms_norm_eps)

    def _rope(self, x: mx.array, position: int | mx.array) -> mx.array:
        if not self.use_rope:
            return x
        return mx.fast.rope(x, self.head_dim, traditional=False, base=self.rope_base, scale=1.0, offset=position)

    def _split(self, x: mx.array, heads: int) -> mx.array:
        rows = x.shape[1]
        return x.reshape(1, rows, heads, self.head_dim).transpose(0, 2, 1, 3)

    def key_value(self, x: mx.array, position: int | mx.array) -> tuple[mx.array, mx.array]:
        keys = self._rope(self.k_norm(self._split(self.k_proj(x), self.kv_heads)), position)
        return keys, self._split(self.v_proj(x), self.kv_heads)

    def __call__(
        self,
        x: mx.array,
        context_keys: mx.array | None,
        context_values: mx.array | None,
        position: int | mx.array,
        mask: mx.array,
    ) -> mx.array:
        queries = self._rope(self.q_norm(self._split(self.q_proj(x), self.heads)), position)
        keys, values = self.key_value(x, position)
        if context_keys is not None and context_values is not None:
            keys = mx.concatenate([context_keys, keys], axis=2)
            values = mx.concatenate([context_values, values], axis=2)
        out = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.head_dim**-0.5, mask=mask
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(1, x.shape[1], -1))


class _SwiGLU(nn.Module):
    def __init__(self, width: int, inner: int):
        super().__init__()
        self.gate_proj = nn.Linear(width, inner, bias=False)
        self.up_proj = nn.Linear(width, inner, bias=False)
        self.down_proj = nn.Linear(inner, width, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _GatedConv(nn.Module):
    """A short causal convolution over the block's rows on both sides of a sublayer.

    Before and after the sublayer, row ``t`` becomes
    ``sum_o (base[o] + dynamic[t, o]) * x[t - o]``: a learned per-channel
    kernel plus a kernel predicted from the sublayer's input, shared by each
    group of channels. It lets a row read its left neighbour directly, which
    keeps late rows of the block from drifting.
    """

    def __init__(self, width: int, kernel: int, group: int):
        super().__init__()
        self.kernel, self.group = kernel, group
        self.base = mx.zeros((2, kernel, width))
        self.dynamic = nn.Linear(width, 2 * kernel * (width // group), bias=False)

    def kernels(self, x: mx.array) -> mx.array:
        """Per-row, per-group kernels for both sides: ``[rows, 2, kernel, groups]``."""

        rows, width = x.shape[1], x.shape[2]
        return self.dynamic(x).reshape(rows, 2, self.kernel, width // self.group)

    def convolve(
        self,
        x: mx.array,
        kernels: mx.array,
        side: int,
        *,
        out_dtype: mx.Dtype | None = None,
    ) -> mx.array:
        rows = x.shape[1]
        target_dt = x.dtype if out_dtype is None else out_dtype
        widen_f32 = target_dt == mx.float32 or x.dtype == mx.float16
        x_in = x.astype(mx.float32) if (widen_f32 and x.dtype != mx.float32) else x
        out = mx.zeros(x.shape, dtype=mx.float32)
        for offset in range(self.kernel):
            shifted = (
                x_in
                if offset == 0
                else mx.pad(x_in[:, : rows - offset], [(0, 0), (offset, 0), (0, 0)])
            )
            base_w = self.base[side, offset]
            per_channel = mx.repeat(kernels[:, side, offset], self.group, axis=-1)
            if widen_f32:
                if base_w.dtype != mx.float32:
                    base_w = base_w.astype(mx.float32)
                if per_channel.dtype != mx.float32:
                    per_channel = per_channel.astype(mx.float32)
            out = out + (base_w + per_channel) * shifted
        return out if out.dtype == target_dt else out.astype(target_dt)


def _rms_norm_to_dtype(norm: nn.RMSNorm, x: mx.array, out_dtype: mx.Dtype) -> mx.array:
    """Apply ``norm`` keeping ``float32`` inputs unnarrowed and casting output to ``out_dtype``."""

    if x.dtype == out_dtype:
        return norm(x)
    w = norm.weight if norm.weight.dtype == x.dtype else norm.weight.astype(x.dtype)
    return mx.fast.rms_norm(x, w, norm.eps).astype(out_dtype)


class _DrafterLayer(nn.Module):
    def __init__(self, spec: BlockDrafterSpec, layer_idx: int = 0):
        super().__init__()
        use_rope = spec.layers[layer_idx].use_rope if layer_idx < len(spec.layers) else True
        self.self_attn = _ContextAttention(spec, use_rope=use_rope)
        self.mlp = _SwiGLU(spec.hidden_size, spec.intermediate_size)
        self.input_layernorm = nn.RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        if spec.head is ProposalHead.PAIRWISE:
            self.attention_conv = _GatedConv(spec.hidden_size, spec.conv_kernel, spec.conv_group)
            self.mlp_conv = _GatedConv(spec.hidden_size, spec.conv_kernel, spec.conv_group)

    def __call__(
        self,
        x: mx.array,
        residual: mx.array,
        context: tuple[mx.array, mx.array],
        position: int | mx.array,
        mask: mx.array,
    ) -> mx.array:
        """``x`` is this layer's normalized input, ``residual`` the stream it adds to."""

        f32_res = x.dtype == mx.float16 or residual.dtype == mx.float32
        res_in = residual if (not f32_res or residual.dtype == mx.float32) else residual.astype(mx.float32)
        attn_delta = self._sublayer(
            "attention_conv",
            x,
            lambda y: self.self_attn(y, *context, position, mask),
            out_dtype=(mx.float32 if f32_res else None),
        )
        if f32_res and attn_delta.dtype != mx.float32:
            attn_delta = attn_delta.astype(mx.float32)
        h = res_in + attn_delta
        mlp_in = _rms_norm_to_dtype(self.post_attention_layernorm, h, x.dtype)
        mlp_delta = self._sublayer(
            "mlp_conv",
            mlp_in,
            self.mlp,
            out_dtype=(mx.float32 if f32_res else None),
        )
        if f32_res and mlp_delta.dtype != mx.float32:
            mlp_delta = mlp_delta.astype(mx.float32)
        return h + mlp_delta

    def _sublayer(
        self,
        conv_name: str,
        x: mx.array,
        body,
        *,
        out_dtype: mx.Dtype | None = None,
    ) -> mx.array:
        conv = getattr(self, conv_name, None)
        if conv is None:
            return body(x)
        kernels = conv.kernels(x)
        return conv.convolve(body(conv.convolve(x, kernels, 0)), kernels, 1, out_dtype=out_dtype)


class _PairwiseSelector(nn.Module):
    """Rescores each row's candidates by how well they follow each possible predecessor."""

    def __init__(self, spec: BlockDrafterSpec):
        super().__init__()
        self.row_projection = nn.Linear(spec.hidden_size, spec.selector_rank, bias=False)
        self.sender_codes = mx.zeros((spec.vocab_size, spec.selector_rank))
        self.candidate_codes = mx.zeros((spec.vocab_size, spec.selector_rank))

    def transitions(self, rows: mx.array, unary: mx.array, senders: mx.array, candidates: mx.array) -> mx.array:
        """``unary[j, c] + <sender_codes[s] * row_projection(rows[j]), candidate_codes[c]>``."""

        projected = self.row_projection(rows)  # [n, r]
        senders_side = self.sender_codes[senders] * projected[:, None, :]  # [n, K, r]
        pair = senders_side @ self.candidate_codes[candidates].swapaxes(1, 2)  # [n, K, K]
        return unary[:, None, :] + pair.astype(mx.float32)


class _CodeBridge(nn.Module):
    """Writes each row's current guess into its right neighbour after every layer.

    A row's hidden state is read through a projection into a unit-length code
    for the token it currently predicts (the anchor uses its token's exact
    code). Each row then receives a gated, low-rank message built from its
    left neighbour's code. The proposal step redoes the last layer's write
    with every candidate predecessor's exact code (``transitions``).
    """

    def __init__(self, spec: BlockDrafterSpec):
        super().__init__()
        bridge = spec.bridge
        assert bridge is not None
        self.code_size, self.rank, self.eps = bridge.code_size, bridge.rank, bridge.eps
        layers, width = spec.num_layers, spec.hidden_size
        self.codebook = mx.zeros((spec.vocab_size, bridge.code_size), dtype=mx.bfloat16)
        self.read = mx.zeros((layers, bridge.code_size, width), dtype=mx.bfloat16)
        self.write = mx.zeros((layers, width, bridge.rank), dtype=mx.bfloat16)
        self.gate = nn.Linear(bridge.code_size, bridge.rank, bias=True)
        self.sender_gate = nn.Linear(bridge.code_size, bridge.rank, bias=False)
        self.value = nn.Linear(bridge.code_size, bridge.rank, bias=False)

    def _exact_codes(self, token_ids: mx.array) -> mx.array:
        return math.sqrt(self.code_size) * self.codebook[token_ids].astype(mx.float32)

    def __call__(self, out: mx.array, layer: int, anchor: mx.array, next_norm: nn.RMSNorm):
        """One write after ``layer``: returns ``(next layer's input, new stream, stash)``."""

        keep_f32 = out.dtype == mx.float32
        if next_norm.weight.dtype in (mx.bfloat16, mx.float16):
            stream_dtype = next_norm.weight.dtype
        else:
            stream_dtype = out.dtype if out.dtype in (mx.bfloat16, mx.float16) else mx.bfloat16
        f = (
            out
            if keep_f32
            else (out if out.dtype == stream_dtype else out.astype(stream_dtype)).astype(mx.float32)
        )
        rms = mx.sqrt(mx.maximum(mx.mean(f * f, axis=-1), _F32_TINY))  # [1, T]
        normalized = (f / (rms[..., None] + self.eps)).astype(stream_dtype)
        read_w = self.read[layer]
        if read_w.dtype != stream_dtype:
            read_w = read_w.astype(stream_dtype)
        projected = (normalized @ read_w.T).astype(mx.float32)
        length = mx.sqrt(mx.sum(projected * projected, axis=-1, keepdims=True))
        codes = (math.sqrt(self.code_size) * projected / (length + self.eps)).astype(stream_dtype)
        anchor_code = self._exact_codes(anchor).astype(stream_dtype).reshape(1, 1, -1)
        codes = mx.concatenate([anchor_code, codes[:, 1:]], axis=1)

        # Row t's gate reads its own code and its left neighbour's; the bias
        # joins in float32, after the three products are rounded.
        gate_w = self.gate.weight if self.gate.weight.dtype == stream_dtype else self.gate.weight.astype(stream_dtype)
        sg_w = self.sender_gate.weight if self.sender_gate.weight.dtype == stream_dtype else self.sender_gate.weight.astype(stream_dtype)
        val_w = self.value.weight if self.value.weight.dtype == stream_dtype else self.value.weight.astype(stream_dtype)
        own_gate = codes @ gate_w.T
        sender_gate = codes @ sg_w.T
        value = codes @ val_w.T
        gate = mx.sigmoid(
            own_gate[:, 1:].astype(mx.float32)
            + sender_gate[:, :-1].astype(mx.float32)
            + self.gate.bias.astype(mx.float32)
        )
        message = gate * value[:, :-1].astype(mx.float32)
        message = mx.concatenate([mx.zeros_like(message[:, :1]), message], axis=1).astype(stream_dtype)
        write_w = self.write[layer]
        if write_w.dtype != stream_dtype:
            write_w = write_w.astype(stream_dtype)
        delta = (message @ write_w.T).astype(mx.float32)
        written_f32 = f + rms[..., None] * delta  # the anchor row's message is zero
        written = written_f32 if keep_f32 else written_f32.astype(stream_dtype)

        x = written_f32 if keep_f32 else written.astype(mx.float32)
        unit = (x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + next_norm.eps)).astype(stream_dtype)
        normed = (unit.astype(mx.float32) * next_norm.weight.astype(mx.float32)).astype(stream_dtype)
        stash = (f[0], rms[0], own_gate[0].astype(mx.float32))
        return normed, written, stash

    def transitions(
        self,
        stash: tuple[mx.array, mx.array, mx.array],
        senders: mx.array,
        candidate_rows: mx.array,
        final_norm: nn.RMSNorm,
    ) -> mx.array:
        """The last write redone per candidate predecessor, scored on the candidates' head rows."""

        raw, rms, own_gate = (part[1:] for part in stash)  # proposal rows only
        codes = self._exact_codes(senders)  # [n, K, C]
        gate = mx.sigmoid(
            own_gate[:, None, :]
            + codes @ self.sender_gate.weight.astype(mx.float32).T
            + self.gate.bias.astype(mx.float32)
        )
        message = gate * (codes @ self.value.weight.astype(mx.float32).T)
        refined = raw[:, None, :] + rms[:, None, None] * (message @ self.write[-1].astype(mx.float32).T)
        scale = mx.rsqrt(mx.mean(refined * refined, axis=-1, keepdims=True) + final_norm.eps)
        normalized = refined * scale * final_norm.weight.astype(mx.float32)
        return normalized @ candidate_rows.swapaxes(1, 2)


class BlockDrafter(nn.Module):
    def __init__(self, spec: BlockDrafterSpec):
        super().__init__()
        self.spec = spec
        self.fc = nn.Linear(len(spec.tap_layers) * spec.hidden_size, spec.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.layers = [_DrafterLayer(spec, idx) for idx in range(len(spec.layers))]
        self.norm = nn.RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        if spec.head is ProposalHead.PAIRWISE:
            self.selector = _PairwiseSelector(spec)
        elif spec.head is ProposalHead.CODE_BRIDGE:
            self.bridge = _CodeBridge(spec)

    def new_ring(self) -> ContextRing:
        return ContextRing(self.spec.num_layers, self.spec.context_window)

    def observe(self, ring: ContextRing, taps: mx.array, position: int) -> None:
        """Add committed positions ``position ..`` (their concatenated taps) to ``ring``."""

        drafter_dt = self.hidden_norm.weight.dtype
        taps_3d = taps.reshape(1, -1, taps.shape[-1])
        if drafter_dt in (mx.bfloat16, mx.float16) and taps_3d.dtype != drafter_dt:
            taps_3d = taps_3d.astype(drafter_dt)
        context = self.hidden_norm(self.fc(taps_3d))
        pairs = [layer.self_attn.key_value(context, position) for layer in self.layers]
        ring.append([k for k, _ in pairs], [v for _, v in pairs], position)

    def observe_path(
        self,
        ring: ContextRing,
        taps: mx.array,
        path_row_indices: Sequence[int],
        position: int,
    ) -> None:
        """Add tree-verified committed rows ``path_row_indices`` (from C4 DecisionCommit) to ``ring``."""
        if not path_row_indices:
            return
        idx = mx.array([int(r) for r in path_row_indices], dtype=mx.int32)
        selected = mx.take(taps, idx, axis=0)
        self.observe(ring, selected, position)

    def propose(
        self, ring: ContextRing, anchor: int, target: TargetHead, *, candidates: int | None = None
    ) -> BlockProposal:
        """Draft the block that follows ``anchor``, which sits at position ``ring.end``."""

        spec = self.spec
        position = ring.end
        block = mx.array([[anchor] + [spec.mask_token_id] * spec.drafts_per_block], dtype=mx.int32)
        h = target.embed(block)
        drafter_dt = self.hidden_norm.weight.dtype
        if drafter_dt in (mx.bfloat16, mx.float16) and h.dtype != drafter_dt:
            h = h.astype(drafter_dt)
        f32_res = h.dtype == mx.float16
        x = self.layers[0].input_layernorm(h)
        residual = h.astype(mx.float32) if f32_res else h
        stash = None
        anchor_id = block[0, 0]
        for index, layer in enumerate(self.layers):
            rk = ring.keys[index]
            rv = ring.values[index]
            layer_win = spec.layers[index].window
            ctx_skip = 0
            if layer_win is not None and rk is not None:
                ctx_len = ring.end - ring.start
                ctx_skip = min(ctx_len, max(0, position - (layer_win - 1) - ring.start))
                if ctx_skip > 0:
                    rk = rk[:, :, ctx_skip:, :]
                    rv = rv[:, :, ctx_skip:, :]
            mask = self._mask(index, ring, position, ctx_skip=ctx_skip)
            out = layer(x, residual, (rk, rv), position, mask)
            next_norm = self.layers[index + 1].input_layernorm if index + 1 < len(self.layers) else self.norm
            if spec.head is ProposalHead.CODE_BRIDGE:
                x, residual, stash = self.bridge(out, index, anchor_id, next_norm)
            else:
                x, residual = _rms_norm_to_dtype(next_norm, out, h.dtype), out

        rows = x[0, 1:]  # the proposal rows; row 0 is the anchor
        logits = target.logits(rows)
        width = candidates if spec.head is ProposalHead.INDEPENDENT else spec.candidates
        if not width:
            raise DrafterSpecError("an independent head needs the request's top-k as its candidate count")
        width = min(int(width), int(spec.vocab_size))
        candidate_ids = mx.argpartition(-logits.astype(mx.float32), kth=width - 1, axis=-1)[:, :width]
        senders = mx.concatenate(
            [mx.full((1, width), anchor, dtype=candidate_ids.dtype), candidate_ids[:-1]], axis=0
        )
        unary = mx.take_along_axis(logits, candidate_ids, axis=-1).astype(mx.float32)
        if spec.head is ProposalHead.PAIRWISE:
            table = self.selector.transitions(rows, unary, senders, candidate_ids)
        elif spec.head is ProposalHead.CODE_BRIDGE:
            table = self.bridge.transitions(stash, senders, target.rows(candidate_ids), self.norm)
        else:
            table = mx.broadcast_to(unary[:, None, :], (unary.shape[0], width, width))
        mx.eval(candidate_ids, table)
        return BlockProposal(
            candidates=np.array(candidate_ids, dtype=np.int64),
            transitions=np.array(table, dtype=np.float32),
            nucleus=spec.head is not ProposalHead.PAIRWISE,
            vocab_size=spec.vocab_size,
        )

    def _mask(
        self, index: int, ring: ContextRing, position: int, *, ctx_skip: int = 0
    ) -> mx.array:
        """Which keys each block row sees: ``[rows, context - ctx_skip + rows]`` booleans."""

        attention = self.spec.layers[index]
        rows = self.spec.block_size
        block_index = mx.arange(rows)
        sees_block = (
            block_index[None, :] <= block_index[:, None]
            if attention.causal
            else mx.ones((rows, rows), dtype=mx.bool_)
        )
        eff_start = ring.start + max(0, int(ctx_skip))
        ctx_len = ring.end - eff_start
        if ctx_len <= 0 or ring.keys[index] is None:
            return sees_block
        row_pos = mx.arange(position, position + rows)[:, None]
        context_pos = mx.arange(eff_start, ring.end)[None, :]
        sees_context = mx.ones((rows, ctx_len), dtype=mx.bool_)
        if attention.window is not None:
            sees_context = (row_pos - context_pos) < attention.window
        return mx.concatenate([sees_context, sees_block], axis=1)


def save_block_drafter(
    drafter: BlockDrafter,
    path: str | Path,
    *,
    model_type: str = "mtplx_block_drafter",
) -> Path:
    """Save an MTPLX-trained block drafter atomically in native MTPLX layout."""
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    params = dict(tree_flatten(drafter.parameters()))
    mx.eval(params)
    params["mtplx_block_drafter_version"] = mx.array(1, dtype=mx.int64)

    weights_tmp = root / ".model.tmp.safetensors"
    weights_dst = root / "model.safetensors"
    mx.save_safetensors(str(weights_tmp), params)
    os.replace(weights_tmp, weights_dst)

    config_dict = drafter.spec.to_config_dict(model_type=model_type)
    quant_info = drafter_quantization_info(drafter)
    if quant_info is not None:
        config_dict["quantization"] = {
            "bits": int(quant_info["bits"]),
            "group_size": int(quant_info["group_size"]),
            "mode": str(quant_info["mode"]),
        }
    config_tmp = root / "config.json.tmp"
    config_dst = root / "config.json"
    config_tmp.write_text(
        json.dumps(config_dict, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(config_tmp, config_dst)
    return root


def load_block_drafter(
    path: str | Path,
    *,
    quant_bits: int | None = None,
    quant_group_size: int = 64,
    quantize_selector: bool = False,
    target_dtype: mx.Dtype | None = None,
) -> BlockDrafter:
    """Load an MTPLX-trained (or compatible) block drafter with strict name and shape checks.

    Supports pre-quantized checkpoints (via ``config.json`` ``quantization`` or
    ``.scales`` tensors) as well as on-the-fly quantization controlled by
    ``quant_bits`` or ``MTPLX_BLOCK_DRAFTER_BITS`` (``4``/``8``; ``0``/``16``
    keeps high precision). When ``target_dtype`` (``mx.float16`` or
    ``mx.bfloat16``) is provided, casts all floating drafter weights, scales,
    biases, norms, gated convolutions, selector projections, and code-bridge
    tensors to ``target_dtype`` before optional quantization so FP16 targets
    never promote ``StaticContextRing`` to FP32 or drop NAX Q4 / shared-4
    drafter attention.
    """

    root = Path(path)
    config_path = root / "config.json" if root.is_dir() else root
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    spec = spec_from_config(raw_config)
    drafter = BlockDrafter(spec)
    tensors: dict[str, mx.array] = {}
    for file in sorted(root.glob("*.safetensors")):
        tensors.update(mx.load(str(file)))
    if not tensors:
        raise FileNotFoundError(f"no weights in {root}")
    named = _our_names(tensors, spec)
    if target_dtype is not None and target_dtype in (mx.float16, mx.bfloat16):
        named = {
            name: (
                tensor.astype(target_dtype)
                if (
                    isinstance(tensor, mx.array)
                    and mx.issubdtype(tensor.dtype, mx.floating)
                    and tensor.dtype != target_dtype
                )
                else tensor
            )
            for name, tensor in named.items()
        }
    prequant = prepare_prequantized_drafter(drafter, raw_config, named)
    drafter.load_weights(list(named.items()), strict=True)
    mx.eval(drafter.parameters())
    if prequant is None:
        effective_bits = resolve_quant_bits(
            quant_bits,
            default_bits=None,
            respect_env=True,
        )
        if effective_bits is not None:
            quantize_block_drafter(
                drafter,
                bits=effective_bits,
                group_size=quant_group_size,
                quantize_selector=quantize_selector,
            )
    return drafter


# Compatible checkpoint tensor renames -> MTPLX native module names.
_RENAMES = (
    ("candidate_selector.hidden_projection.", "selector.row_projection."),
    ("candidate_selector.predecessor_codebook", "selector.sender_codes"),
    ("candidate_selector.successor_codebook", "selector.candidate_codes"),
    ("selected_prefix_bridge.feature_write_weights", "bridge.write"),
    ("selected_prefix_bridge.predecessor_gate.", "bridge.sender_gate."),
    ("selected_prefix_bridge.prev.", "bridge.value."),
    ("selected_prefix_bridge.", "bridge."),
    (".attention_conv.base_kernel", ".attention_conv.base"),
    (".attention_conv.kernel_projection.", ".attention_conv.dynamic."),
    (".mlp_conv.base_kernel", ".mlp_conv.base"),
    (".mlp_conv.kernel_projection.", ".mlp_conv.dynamic."),
)

# Revision markers validated at load time.
_REVISION_MARKERS = {
    "mtplx_block_drafter_version": 1,
    "draft_block_causal_version": 1,
    "last_write_refine_version": 1,
    "selected_prefix_bridge.independent_write_version": 1,
    "selected_prefix_bridge.terminal_disabled_version": 1,
}


def _our_names(tensors: dict[str, mx.array], spec: BlockDrafterSpec) -> dict[str, mx.array]:
    named: dict[str, mx.array] = {}
    for name, tensor in tensors.items():
        name = name.removeprefix("model.")
        if name in _REVISION_MARKERS:
            if int(tensor.item()) != _REVISION_MARKERS[name]:
                raise DrafterSpecError(f"unsupported checkpoint revision {name}={int(tensor.item())}")
            continue
        if name == "selected_prefix_bridge.out.weight":
            # Terminal projection is disabled in this revision.
            if bool(mx.any(tensor != 0).item()):
                raise DrafterSpecError("the checkpoint's terminal bridge projection is not zero")
            continue
        for old, new in _RENAMES:
            if old in name:
                name = name.replace(old, new, 1)
                break
        named[name] = tensor
    if spec.head is ProposalHead.CODE_BRIDGE and "bridge.read" not in named:
        early = named.pop("bridge.early_read_weights")
        last = named.pop("bridge.read_weight")
        named["bridge.read"] = mx.concatenate([early, last[None]], axis=0)
    return named
