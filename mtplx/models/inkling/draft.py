"""The bundled diffusion drafter attends to committed target features and predicts a token chain."""

import os

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import (
    ArraysCache,
    BatchKVCache,
    BatchRotatingKVCache,
    KVCache,
)

from .cache import WindowCache, rollback_batch_kv_cache
from .model import linear, temporal_order_kv
from .precision import AffineWeight

DRAFT_HEAD_BITS_ENV = "MTPLX_INKLING_DRAFT_HEAD_BITS"
DRAFT_QUANT_ENV = "MTPLX_INKLING_DRAFT_QUANT"
_DRAFT_HEAD_VALID_BITS = (4, 6, 8)
_DRAFT_HEAD_GROUP_SIZES = (64, 32)
_DRAFT_HEAD_OFF_VALUES = ("", "0", "off", "false", "no", "none")


def draft_quant_bits() -> int | None:
    """Bit-width for the bundled drafter backbone & SLC-resident folded Markov table.

    Controlled by ``MTPLX_INKLING_DRAFT_QUANT`` (default ``8`` for Q8 g64: ~290 MB RAM saved,
    54.4 MB SLC-resident folded Markov table, target weights 100% untouched, exact target output
    law via ratio acceptance). ``0`` / ``off`` disables for A/B gating.
    """
    raw = os.environ.get(DRAFT_QUANT_ENV, "8").strip().lower()
    if raw in _DRAFT_HEAD_OFF_VALUES:
        return None
    try:
        bits = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{DRAFT_QUANT_ENV} must be off or one of {_DRAFT_HEAD_VALID_BITS}; got {raw!r}"
        ) from exc
    if bits not in _DRAFT_HEAD_VALID_BITS:
        raise ValueError(
            f"{DRAFT_QUANT_ENV} must be off or one of {_DRAFT_HEAD_VALID_BITS}; got {bits}"
        )
    return bits


def _quantize_draft_matrix(matrix, bits: int | None):
    """Quantize a 2D BF16/FP16 drafter matrix to AffineWeight(bits, g64/g32) if eligible."""
    if (
        bits is None
        or not isinstance(matrix, mx.array)
        or matrix.ndim != 2
        or matrix.dtype not in (mx.bfloat16, mx.float16)
    ):
        return matrix
    gs = draft_head_group_size(int(matrix.shape[1]), preferred=64)
    if gs is None:
        return matrix
    codes, scales, biases = mx.quantize(matrix, group_size=gs, bits=bits)
    packed = AffineWeight(codes, scales, biases, bits=bits, group_size=gs)
    mx.eval(packed.codes, packed.scales, packed.biases)
    return packed


def _slice_draft_weight(weight, start: int, end: int):
    if isinstance(weight, AffineWeight):
        return AffineWeight(
            weight.codes[start:end],
            weight.scales[start:end],
            weight.biases[start:end],
            weight.bits,
            weight.group_size,
        )
    return weight[start:end]


def _join_draft_weights(matrices, bits: int | None):
    """Concatenate dense 2D matrices sharing (dtype, cols), optionally quantize to Q8, and
    return ``(joined, zero_copy_row_slices)``."""
    first = matrices[0]
    if not (
        isinstance(first, mx.array)
        and first.ndim == 2
        and all(
            isinstance(m, mx.array) and m.ndim == 2 and m.dtype == first.dtype and m.shape[1] == first.shape[1]
            for m in matrices[1:]
        )
    ):
        return None, [_quantize_draft_matrix(m, bits) for m in matrices]
    joined = mx.concatenate(matrices, axis=0)
    mx.eval(joined)
    packed = _quantize_draft_matrix(joined, bits)
    slices = []
    at = 0
    for m in matrices:
        n = int(m.shape[0])
        slices.append(_slice_draft_weight(packed, at, at + n))
        at += n
    return packed, slices


def draft_head_bits() -> int | None:
    """Configured bit-width for the opt-in draft-only quantized vocabulary head.

    Controlled by ``MTPLX_INKLING_DRAFT_HEAD_BITS`` (default unset/off).
    Accepts ``4``, ``6``, or ``8`` when enabled; leaves the target vocabulary
    head untouched and changes only draft proposal scoring.
    """
    raw = os.environ.get(DRAFT_HEAD_BITS_ENV, "").strip().lower()
    if raw in _DRAFT_HEAD_OFF_VALUES:
        return None
    try:
        bits = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{DRAFT_HEAD_BITS_ENV} must be off or one of {_DRAFT_HEAD_VALID_BITS}; got {raw!r}"
        ) from exc
    if bits not in _DRAFT_HEAD_VALID_BITS:
        raise ValueError(
            f"{DRAFT_HEAD_BITS_ENV} must be off or one of {_DRAFT_HEAD_VALID_BITS}; got {bits}"
        )
    return bits


def draft_head_group_size(width: int, preferred: int = 64) -> int | None:
    """Largest valid affine quantization group size dividing ``width``."""
    width = int(width)
    if width <= 0:
        return None
    if preferred in (32, 64, 128) and width % preferred == 0:
        return int(preferred)
    for size in _DRAFT_HEAD_GROUP_SIZES:
        if width % size == 0:
            return size
    return None


def quantize_draft_head(weight, *, bits: int | None = None, group_size: int = 64) -> AffineWeight | None:
    """Build a draft-only affine-quantized copy of a dense 16-bit vocabulary head.

    Returns ``None`` when the opt-in env flag is off, when ``weight`` is already
    quantized (``AffineWeight`` or ``nn.QuantizedLinear``), when its dtype is
    not BF16/FP16, or when its input width has no valid affine group divisor.
    Never mutates ``weight``.
    """
    target_bits = draft_head_bits() if bits is None else int(bits)
    if target_bits is None:
        return None
    if target_bits not in _DRAFT_HEAD_VALID_BITS:
        raise ValueError(
            f"Draft head bits must be one of {_DRAFT_HEAD_VALID_BITS}; got {target_bits}"
        )
    if isinstance(weight, (AffineWeight, nn.QuantizedLinear)):
        return None
    matrix = weight.weight if isinstance(weight, nn.Linear) else weight
    if (
        not isinstance(matrix, mx.array)
        or matrix.ndim != 2
        or matrix.dtype not in (mx.bfloat16, mx.float16)
        or matrix.shape[0] <= 0
        or matrix.shape[1] <= 0
    ):
        return None
    gs = draft_head_group_size(int(matrix.shape[1]), preferred=group_size)
    if gs is None:
        return None
    codes, scales, biases = mx.quantize(matrix, group_size=gs, bits=target_bits)
    head = AffineWeight(codes, scales, biases, bits=target_bits, group_size=gs)
    mx.eval(head.codes, head.scales, head.biases)
    return head


def _one_launch_mix(features):
    """Whether ``Drafter.mix`` can take its four-tap float32 sum in one launch (lane L7's
    ``fast.commit_launches.mix``, the stock products' and adds' bytes): four taps of one shape
    on a Metal device. ``MTPLX_INKLING_COMMIT_LAUNCHES=0`` keeps the stock operations."""
    import os

    if os.environ.get("MTPLX_INKLING_COMMIT_LAUNCHES", "1").strip().lower() in ("0", "off", "false", "no"):
        return False
    if len(features) != 4 or mx.default_device() != mx.gpu or not mx.metal.is_available():
        return False
    shape = features[0].shape
    if len(shape) != 3 or shape[0] < 1:
        return False
    return all(h.shape == shape for h in features)


def _context_heads(x, weight, name):
    """The context heads a prompt chunk's features feed (the drafter's KV of the prompt): on the width-independent
    prompt read (``fast/prompt_route.py``'s ``invariant`` part) our launch, whose sums do not depend on the rows
    around a row; else the model's product."""
    from .fast.prompt_route import invariant_sums

    if invariant_sums() and isinstance(weight, mx.array) and weight.ndim == 2 and weight.dtype == x.dtype:
        from .fast import prompt_gemm

        flat = x.reshape(-1, x.shape[-1])
        (out,) = prompt_gemm.project(flat, [weight], "drafter_" + name)
        return out.reshape(*x.shape[:-1], weight.shape[0])
    return linear(x, weight)


class DraftBlock(nn.Module):
    def __init__(self, weights, config, index, *, quant_bits: int | None = None):
        super().__init__()
        self.w = weights
        self.cfg = config
        self.window = (
            config["sliding_window_size"]
            if index in config["local_layer_ids"]
            else None
        )
        object.__setattr__(self, "_qkv_weight", None)
        object.__setattr__(self, "_qkv_splits", None)
        object.__setattr__(self, "_kv_ctx_weight", None)
        object.__setattr__(self, "_kv_ctx_split", None)
        object.__setattr__(self, "_gate_up_weight", None)
        object.__setattr__(self, "_gate_up_split", None)
        self._pack_projections(quant_bits)

    def _pack_projections(self, quant_bits: int | None):
        w = self.w
        q_k = "self_attn.q_proj.weight"
        k_k = "self_attn.k_proj.weight"
        v_k = "self_attn.v_proj.weight"
        if q_k in w and k_k in w and v_k in w:
            nq, nk = int(w[q_k].shape[0]), int(w[k_k].shape[0])
            joined, (qw, kw, vw) = _join_draft_weights([w[q_k], w[k_k], w[v_k]], quant_bits)
            w[q_k], w[k_k], w[v_k] = qw, kw, vw
            if joined is not None:
                object.__setattr__(self, "_qkv_weight", joined)
                object.__setattr__(self, "_qkv_splits", (nq, nq + nk))
        kc_k = "self_attn.k_ctx_proj.weight"
        vc_k = "self_attn.v_ctx_proj.weight"
        if kc_k in w and vc_k in w:
            nkc = int(w[kc_k].shape[0])
            joined, (kcw, vcw) = _join_draft_weights([w[kc_k], w[vc_k]], quant_bits)
            w[kc_k], w[vc_k] = kcw, vcw
            if joined is not None:
                object.__setattr__(self, "_kv_ctx_weight", joined)
                object.__setattr__(self, "_kv_ctx_split", nkc)
        g_k = "mlp.gate_proj.weight"
        u_k = "mlp.up_proj.weight"
        if g_k in w and u_k in w:
            ng = int(w[g_k].shape[0])
            joined, (gw, uw) = _join_draft_weights([w[g_k], w[u_k]], quant_bits)
            w[g_k], w[u_k] = gw, uw
            if joined is not None:
                object.__setattr__(self, "_gate_up_weight", joined)
                object.__setattr__(self, "_gate_up_split", ng)
        for single in ("self_attn.o_proj.weight", "mlp.down_proj.weight"):
            if single in w:
                w[single] = _quantize_draft_matrix(w[single], quant_bits)

    def joined_weight_arrays(self) -> list:
        """Underlying arrays of joined projections for native-engine pinning."""
        out = []
        for weight in (self._qkv_weight, self._kv_ctx_weight, self._gate_up_weight):
            if isinstance(weight, AffineWeight):
                out.extend((weight.codes, weight.scales, weight.biases))
            elif isinstance(weight, mx.array):
                out.append(weight)
        return out

    def normalize(self, x, name):
        return mx.fast.rms_norm(x, self.w[name + ".weight"], self.cfg["rms_norm_eps"])

    def heads(self, x, name):
        weight = self.w["self_attn." + name + "_proj.weight"]
        projected = (
            _context_heads(x, weight, name)
            if name.endswith("_ctx")
            else linear(x, weight)
        )
        return projected.reshape(*x.shape[:2], -1, self.cfg["head_dim"]).transpose(
            0, 2, 1, 3
        )

    def project_qkv(self, x):
        """Return ``(q_rows, k_rows, v_rows)`` shaped ``(B, R, H, D)`` in one joined matmul."""
        dim = self.cfg["head_dim"]
        if self._qkv_weight is not None:
            qkv = linear(x, self._qkv_weight)
            s1, s2 = self._qkv_splits
            return (
                qkv[..., :s1].reshape(*x.shape[:2], -1, dim),
                qkv[..., s1:s2].reshape(*x.shape[:2], -1, dim),
                qkv[..., s2:].reshape(*x.shape[:2], -1, dim),
            )
        return (
            linear(x, self.w["self_attn.q_proj.weight"]).reshape(*x.shape[:2], -1, dim),
            linear(x, self.w["self_attn.k_proj.weight"]).reshape(*x.shape[:2], -1, dim),
            linear(x, self.w["self_attn.v_proj.weight"]).reshape(*x.shape[:2], -1, dim),
        )

    def project_kv_ctx(self, x):
        """Return ``(k_ctx_heads, v_ctx_heads)`` shaped ``(B, H, R, D)`` in one joined matmul."""
        from .fast.prompt_route import invariant_sums

        dim = self.cfg["head_dim"]
        if self._kv_ctx_weight is not None and not (
            invariant_sums() and isinstance(self._kv_ctx_weight, mx.array)
        ):
            kv = linear(x, self._kv_ctx_weight)
            s1 = self._kv_ctx_split
            return (
                kv[..., :s1].reshape(*x.shape[:2], -1, dim).transpose(0, 2, 1, 3),
                kv[..., s1:].reshape(*x.shape[:2], -1, dim).transpose(0, 2, 1, 3),
            )
        return self.heads(x, "k_ctx"), self.heads(x, "v_ctx")

    def project_gate_up(self, x):
        """Return ``(gate, up)`` in one joined matmul."""
        if self._gate_up_weight is not None:
            gu = linear(x, self._gate_up_weight)
            s1 = self._gate_up_split
            return gu[..., :s1], gu[..., s1:]
        return (
            linear(x, self.w["mlp.gate_proj.weight"]),
            linear(x, self.w["mlp.up_proj.weight"]),
        )

    def rotate(self, x, pos):
        return mx.fast.rope(
            x,
            self.cfg["head_dim"],
            traditional=False,
            base=self.cfg["rope_theta"],
            scale=1.0,
            offset=pos,
        )

    def observe(self, features, entry):
        is_batched = (
            isinstance(entry, (BatchKVCache, BatchRotatingKVCache))
            or getattr(entry, "left_padding", None) is not None
        )
        pos = entry.offset
        if not is_batched and self.window and features.shape[1] > self.window:
            skip = features.shape[1] - self.window
            pos = pos + skip
            entry.offset = entry.offset + skip
            features = features[:, -self.window :]
        k_heads, values = self.project_kv_ctx(features)
        keys = self.rotate(self.normalize(k_heads, "self_attn.k_norm_ctx"), pos)
        if not is_batched and self.window and features.shape[1] > 1:
            # Lane F1: several rows straight into the ring the next round rebuilds (the same
            # arrays and counters, no host wait there); the generic path where it declines.
            from .fast.draft_ring import observe_rows

            if observe_rows(entry, keys, values):
                return
        entry.update_and_fetch(keys, values)

    def attend(self, x, entry):
        is_batched = (
            isinstance(entry, (BatchKVCache, BatchRotatingKVCache))
            or getattr(entry, "left_padding", None) is not None
        )
        if is_batched:
            if self.window:
                key, value = temporal_order_kv(entry)
                lp = entry.left_padding
                if key.shape[2] > self.window:
                    drop = key.shape[2] - self.window
                    key = key[:, :, -self.window :]
                    value = value[:, :, -self.window :]
                    lp = lp - drop
            else:
                key = entry.keys[..., : entry._idx, :]
                value = entry.values[..., : entry._idx, :]
                lp = entry.left_padding
            q_rows, k_rows, v_rows = self.project_qkv(x)
            q = self.rotate(
                self.normalize(q_rows.transpose(0, 2, 1, 3), "self_attn.q_norm"),
                entry.offset,
            )
            k = self.rotate(
                self.normalize(k_rows.transpose(0, 2, 1, 3), "self_attn.k_norm"),
                entry.offset,
            )
            v = v_rows.transpose(0, 2, 1, 3)
            ctx_len = int(key.shape[2])
            blk_len = int(k.shape[2])
            valid_ctx = mx.arange(ctx_len, dtype=mx.int32)[None, :] >= lp[:, None]
            valid_blk = mx.ones((x.shape[0], blk_len), dtype=mx.bool_)
            mask = mx.concatenate([valid_ctx, valid_blk], axis=1)[:, None, None, :]
            out = mx.fast.scaled_dot_product_attention(
                q,
                mx.concatenate([key, k], axis=2),
                mx.concatenate([value, v], axis=2),
                scale=self.cfg["head_dim"] ** -0.5,
                mask=mask,
            )
            return linear(
                out.transpose(0, 2, 1, 3).reshape(*x.shape[:2], -1),
                self.w["self_attn.o_proj.weight"],
            )
        key, value = entry.state
        if self.window:
            key = entry._temporal_order(entry.keys)[:, :, -self.window :]
            value = entry._temporal_order(entry.values)[:, :, -self.window :]
        q_rows, k_rows, v_rows = self.project_qkv(x)
        q = self.rotate(
            self.normalize(q_rows.transpose(0, 2, 1, 3), "self_attn.q_norm"), entry.offset
        )
        k = self.rotate(
            self.normalize(k_rows.transpose(0, 2, 1, 3), "self_attn.k_norm"), entry.offset
        )
        out = mx.fast.scaled_dot_product_attention(
            q,
            mx.concatenate([key, k], axis=2),
            mx.concatenate([value, v_rows.transpose(0, 2, 1, 3)], axis=2),
            scale=self.cfg["head_dim"] ** -0.5,
        )
        return linear(
            out.transpose(0, 2, 1, 3).reshape(*x.shape[:2], -1),
            self.w["self_attn.o_proj.weight"],
        )

    def __call__(self, hidden, residual, entry):
        use_glue = (
            hidden.shape[0] >= 2
            and hidden.dtype in (mx.bfloat16, mx.float16)
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        )
        if use_glue:
            from .fast import draft_glue

            if draft_glue.enabled():
                eps = self.cfg["rms_norm_eps"]
                if residual is None:
                    x_in = self.normalize(hidden, "input_layernorm").astype(hidden.dtype)
                    carried = hidden
                else:
                    x_in, carried = draft_glue.add_norm(
                        hidden, residual, self.w["input_layernorm.weight"], eps
                    )
                attn = self.attend(x_in, entry)
                x_mlp, carried = draft_glue.add_norm(
                    carried, attn, self.w["post_attention_layernorm.weight"], eps
                )
                gate, up = self.project_gate_up(x_mlp)
                return linear(
                    draft_glue.gate_act(gate, up), self.w["mlp.down_proj.weight"]
                ), carried
        summed = (
            hidden
            if residual is None
            else hidden.astype(mx.float32) + residual.astype(mx.float32)
        )
        attn = self.attend(
            self.normalize(summed, "input_layernorm").astype(hidden.dtype), entry
        )
        summed = summed.astype(hidden.dtype).astype(mx.float32) + attn.astype(
            mx.float32
        )
        x = self.normalize(summed, "post_attention_layernorm").astype(hidden.dtype)
        gate, up = self.project_gate_up(x)
        return linear(
            (nn.silu(gate.astype(mx.float32)) * up.astype(mx.float32)).astype(x.dtype),
            self.w["mlp.down_proj.weight"],
        ), summed.astype(hidden.dtype)


class Drafter(nn.Module):
    def __init__(self, path, config, target):
        super().__init__()
        self.cfg = config
        self.draft_quant = draft_quant_bits()
        weights = mx.load(str(path / "mtp.safetensors"))
        fuse_weight = weights.pop("fuse_weight")
        self.blend = mx.softmax(fuse_weight.astype(mx.float32), axis=-1).astype(
            fuse_weight.dtype
        )
        self.mask = weights.pop("mask_embed")
        self.output_norm = weights.pop("norm.weight")
        self.blocks = []
        for i in range(config["num_hidden_layers"]):
            stem = f"layers.{i}."
            local = {
                k[len(stem) :]: weights.pop(k)
                for k in tuple(weights)
                if k.startswith(stem)
            }
            # Context projections carry their suffix after 'proj' on disk.
            for name in ("k", "v"):
                local[f"self_attn.{name}_ctx_proj.weight"] = local.pop(
                    f"self_attn.{name}_proj_ctx.weight"
                )
            self.blocks.append(DraftBlock(local, config, i, quant_bits=self.draft_quant))
        self.markov = {
            k.removeprefix("markov_head."): weights.pop(k)
            for k in tuple(weights)
            if k.startswith("markov_head.")
        }
        if weights:
            raise ValueError(f"Unknown DSpark tensors: {sorted(weights)}")
        self.width = config["block_size"]
        self.vocab = target.config["unpadded_vocab_size"]
        self.folded = None
        object.__setattr__(self, "_folded_q", None)
        object.__setattr__(self, "_folded_bias", None)
        self.draft_unembed = quantize_draft_head(target.unembed)

    def draft_head(self, target):
        """Vocabulary matrix for draft proposal scoring only; target.unembed stays untouched."""
        head = getattr(self, "draft_unembed", None)
        return target.unembed if head is None else head

    def make_cache(self):
        return [
            WindowCache(max_size=b.window) if b.window else KVCache()
            for b in self.blocks
        ] + [ArraysCache(1)]

    def mix(self, features, row, weight):
        if _one_launch_mix(features):
            # The whole mix in one launch where it applies (lane F1's ``mix_norm``: the sum, the
            # norm, the gain and the cast); else the four-tap float32 sum in one launch, the same
            # bytes as the products and adds below (lane L7's ``mix``), then the same RMS norm.
            from .fast.commit_launches import mix as one_launch_mix, mix_norm

            whole = mix_norm(features, self.blend, row, weight, self.cfg["rms_norm_eps"])
            if whole is not None:
                return whole
            return one_launch_mix(features, self.blend[row], weight, self.cfg["rms_norm_eps"])
        dtype = features[0].dtype
        mixed = sum(
            h.astype(mx.float32) * self.blend[row, i].astype(mx.float32)
            for i, h in enumerate(features)
        )
        return mx.fast.rms_norm(mixed, weight, self.cfg["rms_norm_eps"]).astype(dtype)

    def observe(self, captures, cache):
        for row, block in enumerate(self.blocks):
            features = self.mix(captures, row, block.w["dflare_norm.weight"])
            block.observe(features, cache[row])
        cache[-1][0] = self.mix(
            [h[:, -1:] for h in captures], -1, self.markov["dflare_norm.weight"]
        )

    def observe_batch(self, captures, cache, kept_by_row, total: int):
        """Observe verified target captures for ``B`` concurrent rows with ragged
        committed counts ``kept_by_row`` (each in ``1..total``)."""
        kept = [int(k) for k in kept_by_row]
        max_kept = max(kept)
        obs_captures = (
            [h[:, :max_kept] for h in captures] if max_kept < int(total) else captures
        )
        for row, block in enumerate(self.blocks):
            features = self.mix(obs_captures, row, block.w["dflare_norm.weight"])
            block.observe(features, cache[row])
            rollback_batch_kv_cache(cache[row], kept, max_kept)
        if len(set(kept)) == 1:
            last_idx = kept[0] - 1
            last_captures = [h[:, last_idx : last_idx + 1, :] for h in obs_captures]
        else:
            idx = mx.array([k - 1 for k in kept], dtype=mx.int32)[:, None, None]
            last_captures = [mx.take_along_axis(h, idx, axis=1) for h in obs_captures]
        cache[-1][0] = self.mix(
            last_captures, -1, self.markov["dflare_norm.weight"]
        )

    def fold_packed(self, head):
        """SLC-resident Q8 (g64) folded Markov projection ``(AffineWeight, bias)`` built tile by
        tile (54.4 MB vs 102.4 MB dense BF16; never materializes the 102.4 MB dense table), or
        ``None`` when ``MTPLX_INKLING_DRAFT_QUANT=0`` or ``markov_rank`` has no affine group size."""
        bits = getattr(self, "draft_quant", None)
        if bits is None:
            return None
        w = self.markov["hidden_out.weight"]
        b = self.markov["hidden_out.bias"]
        if w.dtype not in (mx.bfloat16, mx.float16):
            return None
        gs = draft_head_group_size(int(w.shape[1]), preferred=64)
        if gs is None:
            return None
        if self._folded_q is None:
            wf = w.astype(mx.float32)
            bf = b.astype(mx.float32)
            c_tiles, s_tiles, z_tiles, b_tiles = [], [], [], []
            for first in range(0, self.vocab, 4096):
                end = min(first + 4096, self.vocab)
                rows = (
                    head.rows(first, end)
                    if isinstance(head, AffineWeight)
                    else head[first:end]
                )
                rf = rows.astype(mx.float32)
                tile_w = (rf @ wf).astype(w.dtype)
                tile_b = (rf @ bf).astype(w.dtype)
                c, s, z = mx.quantize(tile_w, group_size=gs, bits=bits)
                mx.eval(c, s, z, tile_b)
                c_tiles.append(c)
                s_tiles.append(s)
                z_tiles.append(z)
                b_tiles.append(tile_b)
            codes = mx.concatenate(c_tiles, axis=0)
            scales = mx.concatenate(s_tiles, axis=0)
            biases = mx.concatenate(z_tiles, axis=0)
            bias = mx.concatenate(b_tiles, axis=0)
            mx.eval(codes, scales, biases, bias)
            object.__setattr__(self, "_folded_q", AffineWeight(codes, scales, biases, bits=bits, group_size=gs))
            object.__setattr__(self, "_folded_bias", bias)
        return self._folded_q, self._folded_bias

    def fold(self, head):
        if self.folded is None:
            w, b = self.markov["hidden_out.weight"], self.markov["hidden_out.bias"]
            projection = mx.concatenate([w, b[:, None]], axis=1).astype(mx.float32)
            tiles = []
            for first in range(0, self.vocab, 4096):
                end = min(first + 4096, self.vocab)
                rows = (
                    head.rows(first, end)
                    if isinstance(head, AffineWeight)
                    else head[first:end]
                )
                tile = (rows.astype(mx.float32) @ projection).astype(w.dtype)
                mx.eval(tile)
                tiles.append(tile)
            self.folded = mx.concatenate(tiles)
            mx.eval(self.folded)
        return self.folded

    def propose(self, target, anchor, cache, count, *, select_token=None):
        """An explicit sampler selects from each complete Markov logits row."""
        if not 1 <= count < self.width:
            raise ValueError("DSpark proposal count exceeds its trained block")
        embed = target.embed_tokens(mx.array([[anchor]]))
        dtype = embed.dtype
        masks = mx.broadcast_to(self.mask, (1, self.width - 1, embed.shape[-1]))
        h, residual = mx.concatenate([embed, masks], axis=1), None
        for i, block in enumerate(self.blocks):
            h, residual = block(h, residual, cache[i])
        h = mx.fast.rms_norm(
            h.astype(mx.float32) + residual.astype(mx.float32),
            self.output_norm,
            self.cfg["rms_norm_eps"],
        ).astype(dtype)[:, 1 : count + 1]
        base = linear(h, self.draft_head(target))[..., : self.vocab]
        rank = self.cfg["markov_rank"]
        weights = self.markov["rnn_proj.weight"].astype(mx.float32)
        inputs = mx.concatenate([h, mx.broadcast_to(cache[-1][0], h.shape)], axis=-1)
        conditioned = linear(
            inputs.astype(mx.float32), weights[:, 2 * rank :]
        ) + self.markov["rnn_proj.bias"].astype(mx.float32)
        packed_fold = self.fold_packed(target.unembed) if hasattr(self, "fold_packed") else None
        folded = None if packed_fold is not None else self.fold(target.unembed)
        state, prev = mx.zeros((1, rank), dtype), mx.array([anchor])
        guesses = []
        for i in range(count):
            inputs = mx.concatenate(
                [state, self.markov["markov_w1.weight"][prev]], axis=-1
            )
            update = (
                linear(inputs.astype(mx.float32), weights[:, : 2 * rank])
                + conditioned[:, i]
            ).astype(dtype)
            gate, candidate, output = mx.split(update, 3, axis=-1)
            gate = mx.sigmoid(gate.astype(mx.float32)).astype(dtype)
            state = gate * state + (1 - gate) * mx.tanh(
                candidate.astype(mx.float32)
            ).astype(dtype)
            signal = mx.tanh(output.astype(mx.float32)).astype(dtype)
            if packed_fold is not None:
                fq, fb = packed_fold
                bias = fq.product(signal) + fb
            else:
                bias = mx.addmm(folded[:, -1], signal, folded[:, :-1].T)
            scores = base[:, i] + bias
            prev = (
                mx.argmax(scores, axis=-1)
                if select_token is None
                else mx.array([select_token(scores[0])])
            )
            guesses.append(prev)
        return mx.stack(guesses, axis=-1)[0]

    def propose_batch(self, target, anchors, cache, count, *, select_tokens=None):
        """Propose ``count`` draft tokens for ``B`` concurrent rows in one pass.

        Shares all drafter transformer, LM head, and Markov head weight reads
        across the entire batch. ``anchors`` is a length-``B`` sequence or 1D
        ``mx.array`` of anchor token ids. When ``select_tokens`` is provided,
        it is called as ``select_tokens(step_idx, scores_bxv)`` and must return
        a length-``B`` ``mx.array`` of integer token ids. Returns an
        ``[B, count]`` ``int32`` array.
        """
        if not 1 <= count < self.width:
            raise ValueError("DSpark proposal count exceeds its trained block")
        anchor_arr = (
            anchors.astype(mx.int32).reshape(-1)
            if isinstance(anchors, mx.array)
            else mx.array([int(a) for a in anchors], dtype=mx.int32)
        )
        batch = int(anchor_arr.shape[0])
        embed = target.embed_tokens(anchor_arr[:, None])
        dtype = embed.dtype
        masks = mx.broadcast_to(self.mask, (batch, self.width - 1, embed.shape[-1]))
        h, residual = mx.concatenate([embed, masks], axis=1), None
        for i, block in enumerate(self.blocks):
            h, residual = block(h, residual, cache[i])
        h = mx.fast.rms_norm(
            h.astype(mx.float32) + residual.astype(mx.float32),
            self.output_norm,
            self.cfg["rms_norm_eps"],
        ).astype(dtype)[:, 1 : count + 1]
        base = linear(h, self.draft_head(target))[..., : self.vocab]
        rank = self.cfg["markov_rank"]
        rnn_w_raw = self.markov["rnn_proj.weight"]
        rnn_w_cond = rnn_w_raw[:, 2 * rank :]
        if rnn_w_cond.dtype != mx.float32:
            rnn_w_cond = rnn_w_cond.astype(mx.float32)
        inputs = mx.concatenate([h, mx.broadcast_to(cache[-1][0], h.shape)], axis=-1)
        conditioned = linear(
            inputs.astype(mx.float32), rnn_w_cond
        ) + self.markov["rnn_proj.bias"].astype(mx.float32)
        packed_fold = self.fold_packed(target.unembed) if hasattr(self, "fold_packed") else None
        folded = None if packed_fold is not None else self.fold(target.unembed)
        use_fused_markov = (
            mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and os.environ.get("MTPLX_INKLING_MARKOV_FUSED", "1").strip().lower()
            not in ("0", "off", "false", "no", "")
        )
        batch_rnn_fn = None
        batch_fold_q8_fn = None
        if use_fused_markov:
            from .fast.batch_kernels import (
                batch_markov_fold_q8_add,
                batch_markov_rnn_step,
            )

            batch_rnn_fn = batch_markov_rnn_step
            batch_fold_q8_fn = batch_markov_fold_q8_add
        rnn_w_step = None
        table = self.markov["markov_w1.weight"]
        state, prev = mx.zeros((batch, rank), dtype), anchor_arr
        guesses = []
        for i in range(count):
            fused_step = (
                batch_rnn_fn(state, table, prev, rnn_w_raw, conditioned[:, i])
                if batch_rnn_fn is not None
                else None
            )
            if fused_step is not None:
                state, signal = fused_step
            else:
                if rnn_w_step is None:
                    rnn_w_step = (
                        rnn_w_raw[:, : 2 * rank]
                        if rnn_w_raw.dtype == mx.float32
                        else rnn_w_raw[:, : 2 * rank].astype(mx.float32)
                    )
                step_in = mx.concatenate([state, table[prev]], axis=-1)
                update = (
                    linear(step_in.astype(mx.float32), rnn_w_step) + conditioned[:, i]
                ).astype(dtype)
                gate, candidate, output = mx.split(update, 3, axis=-1)
                gate = mx.sigmoid(gate.astype(mx.float32)).astype(dtype)
                state = gate * state + (1 - gate) * mx.tanh(
                    candidate.astype(mx.float32)
                ).astype(dtype)
                signal = mx.tanh(output.astype(mx.float32)).astype(dtype)
            scores = None
            if packed_fold is not None:
                fq, fb = packed_fold
                if batch_fold_q8_fn is not None:
                    scores = batch_fold_q8_fn(signal, base[:, i], fq, fb)
                if scores is None:
                    scores = base[:, i] + (fq.product(signal) + fb)
            else:
                bias = mx.addmm(folded[:, -1], signal, folded[:, :-1].T)
                scores = base[:, i] + bias
            if select_tokens is None:
                prev = mx.argmax(scores, axis=-1).astype(mx.int32)
            else:
                chosen = select_tokens(i, scores)
                prev = (
                    chosen.astype(mx.int32).reshape(batch)
                    if isinstance(chosen, mx.array)
                    else mx.array([int(t) for t in chosen], dtype=mx.int32)
                )
            guesses.append(prev)
        return mx.stack(guesses, axis=1)
