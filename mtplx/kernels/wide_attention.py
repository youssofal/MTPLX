"""Scale wide verify queries, score grouped keys and apply their boolean mask in one pass."""

import re
from functools import lru_cache

import mlx.core as mx

from . import launch_cuts
from .first_use import gpu_minima

CUT = "verify_wide_attention"


@lru_cache(maxsize=1)
def _scores():
    return mx.fast.metal_kernel(
        name="mtplx_verify_wide_scores", input_names=["query", "keys", "visible", "scale"],
        output_names=["scores"], source=r"""
            const uint lane = thread_index_in_simdgroup;
            const uint col = (threadgroup_position_in_grid.x * SUBGROUPS + simdgroup_index_in_threadgroup)
                             * (32 / K_LANES) + lane / K_LANES;
            if (col >= N) return;
            const uint chunk = threadgroup_position_in_grid.y * VECS;
            const uint hk = threadgroup_position_in_grid.z;
            const uint k_lane = lane % K_LANES;
            const uint first = hk * GQA * ROWS + chunk;
            const float q_scale = float(scale);
            bool keep[VECS], any_visible = false;
            for (uint v = 0; v < VECS; ++v) {
                keep[v] = chunk + v < GQA * ROWS && visible[((chunk + v) % ROWS) * N + col];
                any_visible |= keep[v];
            }
            float acc[VECS] = {};
            if (any_visible) {
                for (uint i = k_lane * 4; i < D; i += K_LANES * 4) {
                    const device T *k = keys + (hk * N + col) * D + i;
                    const float4 w = float4(float(k[0]), float(k[1]), float(k[2]), float(k[3]));
                    for (uint v = 0; v < VECS; ++v) {
                        if (keep[v]) {
                            const device T *q = query + (first + v) * D + i;
                            const float4 x = float4(float(T(float(q[0]) * q_scale)), float(T(float(q[1]) * q_scale)),
                                                    float(T(float(q[2]) * q_scale)), float(T(float(q[3]) * q_scale)));
                            acc[v] += dot(w, x);
                        }
                    }
                }
                for (uint v = 0; v < VECS; ++v) {
                    for (ushort stride = K_LANES / 2; stride > 0; stride >>= 1)
                        acc[v] += simd_shuffle_down(acc[v], stride);
                }
            }
            if (k_lane == 0) {
                for (uint v = 0; v < VECS && chunk + v < GQA * ROWS; ++v)
                    scores[(first + v) * N + col] = keep[v] ? T(acc[v]) : Limits<T>::finite_min;
            }
        """,
    )


def scores(query, keys, mask, scale, *, lanes=32, vectors=8, subgroups=4):
    _, hq, rows, d = query.shape
    _, hk, n, _ = keys.shape
    gqa = hq // hk
    cols = subgroups * (32 // lanes)
    (out,) = _scores()(
        # The stock SDPA scales the query by a scalar of the query's own
        # type before the grouped key product. Promote that scalar for
        # multiplication only after its first rounding.
        inputs=[query, keys, mask, mx.array(scale, dtype=query.dtype)],
        template=[("T", query.dtype), ("D", d), ("N", n), ("ROWS", rows), ("GQA", gqa),
                  ("VECS", vectors), ("SUBGROUPS", subgroups), ("K_LANES", lanes)],
        grid=(32 * subgroups * ((n + cols - 1) // cols),
              (gqa * rows + vectors - 1) // vectors, hk),
        threadgroup=(32 * subgroups, 1, 1), output_shapes=[(1, hq, rows, n)], output_dtypes=[query.dtype],
    )
    return out


def attend(query, keys, values, mask, scale, *, lanes=32, vectors=8):
    _, hq, rows, d = query.shape
    _, hk, n, _ = keys.shape
    p = mx.softmax(scores(query, keys, mask, scale, lanes=lanes, vectors=vectors), axis=-1, precise=True)
    return (p.reshape(1, hk, hq // hk, rows, n) @ values[:, :, None]).reshape(1, hq, rows, d)


def _plan(proofs, dtype, heads, kv_heads, rows, n, d, scale):
    from mtplx.engine.runtime import Engine

    shape = [str(dtype), heads, kv_heads, rows, n, d, scale]

    def inputs(seed, end):
        seeds = mx.random.split(mx.random.key(seed), 3)
        q, k, v = [mx.random.normal(s, key=key).astype(dtype) for s, key in
                   zip(((1, heads, rows, d), (1, kv_heads, n, d), (1, kv_heads, n, d)), seeds)]
        mask = mx.arange(n)[None, :] <= mx.arange(end - rows, end)[:, None]
        return [q, k, v, mask]

    @mx.compile
    def stock(q, k, v, m):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=m)

    def candidate(lanes):
        return mx.compile(lambda q, k, v, m: attend(q, k, v, m, scale, lanes=lanes))

    def prove():
        engine = Engine(label=CUT)
        operands = inputs(8301, n)
        mx.eval(operands)
        program, _ = engine.record_function(stock, operands, name="stock masked verify attention")
        matches = [m for step in program.ir.steps if
                   (m := re.fullmatch(r"gemv_wide_[a-z0-9]+_nv\d+_kl(16|32)_nc\d+_axpby0", step.kernel_name))]
        if len(matches) != 1:
            return None, "stock selected another query-key reduction"
        lanes = int(matches[0][1])
        trial = candidate(lanes)
        for i, end in enumerate((n, max(rows, n // 3), rows)):
            args = operands if i == 0 else inputs(8301 + i, end)
            q, k, _, mask = args
            grouped = (q * mx.array(scale, dtype=dtype)).reshape(1, kv_heads, heads // kv_heads, rows, d)
            unmasked = (grouped @ k[:, :, None].swapaxes(-1, -2)).reshape(1, heads, rows, n)
            expected_scores = mx.where(mask, unmasked, mx.array(mx.finfo(dtype).min, dtype))
            if not launch_cuts.bits_equal(expected_scores, scores(q, k, mask, scale, lanes=lanes)):
                return None, "the masked query-key scores differ from the stock reduction"
            if not launch_cuts.bits_equal(stock(*args), trial(*args)):
                return None, "the masked attention output differs from the stock reduction"
        return lanes, None

    def race(lanes):
        # Time the longest visible prefix of the bank. Masked tail rows can exit earlier.
        return gpu_minima(stock, candidate(lanes), inputs(8304, n))

    return proofs.decide(CUT, shape, prove, race=race)


def install(attentions, proofs):
    if not launch_cuts.serves(CUT):
        return
    plans = {}
    for attn in attentions:
        attn._mtplx_wide_attention = (proofs, plans)


def prepare(runtime, cache, rows):
    """Prove the actual bank shape once, outside the trace that will consume it."""
    if rows <= 4 or rows not in launch_cuts.DECODE_WIDTHS or not launch_cuts.requested(CUT):
        return
    from mtplx.graphbank import TensorOffsetKVCache

    model = getattr(runtime, "model", None)
    text = getattr(model, "language_model", model)
    layers = getattr(getattr(text, "model", text), "layers", ())
    for layer, entry in zip(layers, cache):
        attn = getattr(layer, "self_attn", None)
        binding = getattr(attn, "_mtplx_wide_attention", None)
        if binding is None or type(entry) is not TensorOffsetKVCache:
            continue
        k = entry.keys
        if k is None or k.ndim != 4 or k.shape[0] != 1 or k.dtype not in (mx.bfloat16, mx.float16):
            continue
        _, hk, n, d = k.shape
        heads = attn.num_attention_heads
        # The reproduced GEMV remainder loop covers D/4 < 8*lanes. Both
        # supported head widths meet that bound for 16 and 32 reduction lanes.
        if (d not in (128, 256) or hk != attn.num_key_value_heads or heads % hk or n < rows
                or (getattr(attn, "_mtplx_gqa_packed_sdpa_enabled", False)
                    and n >= getattr(attn, "_mtplx_gqa_packed_sdpa_threshold", 8192))):
            continue
        proofs, plans = binding
        key = (k.dtype, heads, hk, rows, n, d, attn.scale)
        if key not in plans:
            from mtplx.system_memory import admission_shortfall_bytes, read_system_memory

            # Random key/value banks, two score buffers, and the recorder's
            # private copies must fit before this first use can allocate them.
            scratch = 4 * (2 * k.nbytes + heads * rows * n * k.dtype.size)
            if admission_shortfall_bytes(read_system_memory(), growth_bytes=scratch, floor="shed"):
                launch_cuts.declined(CUT, "memory admission for the wide attention check")
                return
            lanes, reason = _plan(proofs, *key)
            plans[key] = lanes
            if lanes is None:
                launch_cuts.declined(CUT, f"install, {rows} rows and {n} keys: {reason}")


def output(attn, query, keys, values, mask):
    binding = getattr(attn, "_mtplx_wide_attention", None)
    if (binding is None or not launch_cuts.requested(CUT) or query.ndim != 4
            or query.shape[2] <= 4 or query.shape[2] not in launch_cuts.DECODE_WIDTHS):
        return None
    if launch_cuts.call_context() != launch_cuts.COMPILED:
        return None
    if (not isinstance(keys, mx.array) or not isinstance(values, mx.array) or not isinstance(mask, mx.array)
            or keys.ndim != 4 or query.shape[0] != 1 or keys.shape[0] != 1
            or values.shape != keys.shape or query.shape[-1] != keys.shape[-1]
            or keys.dtype != query.dtype or values.dtype != query.dtype or mask.dtype != mx.bool_
            or mask.shape != (query.shape[2], keys.shape[2])):
        launch_cuts.declined(CUT, "wide attention tensor or mask layout")
        return None
    key = (query.dtype, query.shape[1], keys.shape[1], query.shape[2], keys.shape[2], query.shape[-1], attn.scale)
    if key not in binding[1]:
        launch_cuts.declined(CUT, "wide attention capacity has no tested plan")
        return None
    lanes = binding[1][key]
    if lanes is None:
        launch_cuts.declined(CUT, f"{query.shape[2]} rows and {keys.shape[2]} keys did not pass first use")
        return None
    launch_cuts.engaged(CUT)
    return attend(query, keys, values, mask, attn.scale, lanes=lanes)


launch_cuts.register(CUT, "A", "combine query scaling, the grouped key product and the verify mask",
                     lambda: None if mx.metal.is_available() else "no Metal device",
                     bind_hybrid=lambda h: install(h.attentions, h.proofs), replay_markers=("mtplx_verify_wide_scores_",))
