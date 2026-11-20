"""Gather and dequantize a short window of affine token embeddings in one dispatch."""
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

from . import launch_cuts
from .first_use import Mismatch

CUT = "verify_token_embedding"
_ATTR = "_mtplx_verified_token_embedding"


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="mtplx_affine_token_embedding", input_names=["ids", "words", "scales", "biases"], output_names=["out"],
        source=r"""
            const uint col = thread_position_in_grid.x, r = thread_position_in_grid.y;
            long id = long(ids[r]);
            if (id < 0) id += VOCAB;
            if (id < 0 || id >= VOCAB) {
                out[r * D + col] = T(0);
                return;
            }
            const uint bit = col * BITS, at = bit / 32, shift = bit % 32;
            const device uint *row = words + ulong(id) * WORDS;
            uint code = row[at] >> shift;
            if (shift + BITS > 32) code |= row[at+1] << (32-shift);
            const T value = T(code & ((1u << BITS) - 1));
            const ulong group = ulong(id) * (D / GS) + col / GS;
            // The affine product rounds to its element type before the bias.
            out[r * D + col] = T(T(value * scales[group]) + biases[group]);
        """,
    )


def _rows(layer, ids):
    width = layer.dims
    return _kernel()(
        inputs=[ids, layer.weight, layer.scales, layer.biases],
        template=[("T", layer.scales.dtype), ("D", width), ("VOCAB", layer.num_embeddings),
                  ("GS", layer.group_size), ("BITS", layer.bits), ("WORDS", layer.weight.shape[1])],
        grid=(width, ids.size, 1), threadgroup=(min(256, width), 1, 1),
        output_shapes=[(*ids.shape, width)], output_dtypes=[layer.scales.dtype],
    )[0]


def _prove(layer):
    stock = mx.compile(lambda ids: layer(ids))
    joined = mx.compile(lambda ids: _rows(layer, ids))
    last = layer.num_embeddings - 1
    for n in launch_cuts.DECODE_WIDTHS:
        picks = [((i + 1) * 7349) % layer.num_embeddings for i in range(n)]
        picks[-1] = last
        for dtype in (mx.uint32, mx.int32):
            second = list(reversed(picks))
            second[0] = -layer.num_embeddings if dtype == mx.int32 else 0
            ids = mx.array([picks, second], dtype=dtype)
            if (not launch_cuts.bits_equal(layer(ids), _rows(layer, ids))
                    or not launch_cuts.bits_equal(stock(ids), joined(ids))):
                return None, Mismatch(f"affine embedding bits differ at {n} rows with {dtype} token IDs")
    return True, None


def install(hybrid):
    layer = getattr(getattr(hybrid.text, "model", hybrid.text), "embed_tokens", None)
    if not launch_cuts.serves(CUT):
        return
    if type(layer) is not nn.QuantizedEmbedding:
        launch_cuts.declined(CUT, "the token embedding has its own index operation or packing")
        return
    setattr(layer, _ATTR, None)
    config = hybrid.config.get("text_config", hybrid.config)
    if (layer.mode != "affine" or layer.bits not in (4, 5, 6, 8)
            or layer.group_size not in (32, 64) or layer.dims != config.get("hidden_size")
            or layer.num_embeddings != config.get("vocab_size") or layer.dims % layer.group_size
            or layer.weight.dtype != mx.uint32 or layer.scales.dtype not in (mx.bfloat16, mx.float16)
            or layer.biases is None or layer.biases.dtype != layer.scales.dtype
            or layer.scales.shape != (layer.num_embeddings, layer.dims // layer.group_size)
            or layer.biases.shape != layer.scales.shape
            or layer.weight.shape != (layer.num_embeddings, layer.dims * layer.bits // 32)):
        launch_cuts.declined(CUT, "the affine embedding type or table geometry differs from the configuration")
        return
    shape = [str(layer.scales.dtype), layer.num_embeddings, layer.dims, layer.bits, layer.group_size]
    passed, reason = hybrid.proofs.decide(CUT, shape, lambda: _prove(layer))
    if passed:
        setattr(layer, _ATTR, (layer.weight, layer.scales, layer.biases, layer.dims, layer.num_embeddings,
                              layer.bits, layer.group_size, layer.mode))
    else:
        launch_cuts.declined(CUT, reason)


def lookup(layer, ids):
    bound = getattr(layer, _ATTR, None)
    if (bound is None or not launch_cuts.requested(CUT) or not isinstance(ids, mx.array) or ids.ndim not in (1, 2)
            or ids.shape[-1] not in launch_cuts.DECODE_WIDTHS or not ids.size):
        return layer(ids)
    settings = (layer.dims, layer.num_embeddings, layer.bits, layer.group_size, layer.mode)
    if (ids.dtype not in (mx.int32, mx.uint32) or layer.weight is not bound[0] or layer.scales is not bound[1]
            or layer.biases is not bound[2] or settings != bound[3:]):
        launch_cuts.declined(CUT, "token index type or embedding tables changed after the bit proof")
        return layer(ids)
    launch_cuts.engaged(CUT)
    return _rows(layer, ids)


launch_cuts.register(CUT, "A", "gather affine weights, scales and biases directly into token embeddings",
                     lambda: None if mx.metal.is_available() else "no Metal device",
                     bind_hybrid=install, replay_markers=("mtplx_affine_token_embedding_",))
