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

"""Packed-row GQA verify attention for tiny query windows over long KV.

Why this kernel exists (2026-07-05 speed war, Lane A):

MLX's fused SDPA routes q_len 2..8 to ``sdpa_vector_2pass`` with a
``(32, gqa, q_len)`` threadgroup — every (gqa x q_len) simdgroup issues its
own device loads for the *same* KV rows.  At the Qwen3.6-27B verify shape
(Hq=24, Hk=4, D=256, q_len=4) that measured ~160 GB/s useful KV bandwidth at
128k context vs ~387 GB/s for the q=1 vector kernel — the single largest
term of the long-context decode wall (49 ms of a 152 ms verify call).

This kernel keeps the q=1 thread topology — threadgroup ``(32, gqa, 1)``,
one KV block-lane streamed exactly once per simdgroup — and carries all
``q_len`` query rows in registers.  The per-row score reductions are packed
into a single ``float4`` simd_shuffle_xor butterfly so the shuffle-chain
latency is paid once per KV row instead of ``q_len`` times.  Measured
2026-07-05 (M5 Max, bf16, per-iteration eval): 207 GB/s useful at 128k
(+27% vs fused q=4), 185 GB/s at 65k (+22%), ties-or-wins at 16k.  Max
|diff| vs an fp32 reference: 0.0011 (stock fused: 0.0006) — same numeric
class; acceptance-decision parity is gated separately before any default.

Contract:
- ``queries``: ``[1, Hq, q_len, D]`` bf16/fp16, ``2 <= q_len <= 8`` (rows
  0..3 in the original float4 bank; rows 4..7 in a second bank added for
  the 2026-07-21 D4 campaign — q_len 5 is depth 4's verify window. The
  second bank compiles out at QL <= 4, keeping the shipping D3 shape
  byte-identical).
- ``keys``/``values``: the FULL capacity-padded contiguous buffers
  (``KVCache.keys`` / ``TensorOffsetKVCache.cache[0]``) — never the
  ``[..., :offset, :]`` views, which would force a whole-buffer copy.
- ``offset``: rows in use (python int or int32 scalar ``mx.array`` for
  compiled graphs).  Rows ``>= offset`` are never read.
- Semantics: tail-causal — query row ``j`` attends to rows
  ``n <= offset - q_len + j`` — identical to ``make_mask``'s tail window
  and to fused SDPA's ``mask="causal"`` with a KV cache.
"""

from __future__ import annotations

from functools import lru_cache
import math
import os

import mlx.core as mx

from .hc_prefill import M1_MAX_THREADS, device_threadgroup_cap
from .sdpa_2pass_paged import _paged_reduce_kernel, unnormalized_partials_dtype
from .sdpa_2pass import _compute_blocks

# F23b (2026-08-16): contract bails, keyed by the first gate that declined.
# Every ``return None`` below silently routes the caller back to fused SDPA
# — "looks like turbo, runs stock" is invisible without this. Import-stable
# surface for /health; increments happen ONLY on bail paths (an engaged
# call never touches this dict).
gqa_packed_bail_counts: dict[str, int] = {}


def _bail(reason: str) -> None:
    gqa_packed_bail_counts[reason] = gqa_packed_bail_counts.get(reason, 0) + 1
    return None


def _env_blocks_override() -> int:
    raw = (os.environ.get("MTPLX_GQA_PACKED_SDPA_BLOCKS") or "").strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _blocks_for_capacity(capacity: int) -> int:
    """Block-lane count tuned on M5 Max (2026-07-05 race, proto5)."""

    override = _env_blocks_override()
    if override:
        return override
    if capacity >= 65536:
        return 1024
    if capacity >= 16384:
        return 512
    return 256


@lru_cache(maxsize=None)
def _packed_partials_kernel():
    if not mx.metal.is_available():
        return None

    # QL is a template constant in [2, 8]. Rows 0..3 ride the first float4
    # bank; rows 4..7 ride a second bank that compiles out entirely at
    # QL <= 4 (the 2026-07-05 shipping shape pays zero extra cost). Lanes
    # above QL inside a bank are dead weight (zero query, never written).
    source = """
        constexpr int BD = 32;
        constexpr int qk_per_thread = D / BD;
        constexpr int v_per_thread = V / BD;
        constexpr int QH = (QL > 4) ? (QL - 4) : 0;

        typedef float U;

        const int kv_head_idx = threadgroup_position_in_grid.x;
        const int block_idx = threadgroup_position_in_grid.z;
        const int gqa_idx = thread_position_in_threadgroup.y;
        const int simd_lid = thread_index_in_simdgroup;
        const int n_kv = static_cast<int>(offset[0]);

        const int q_head_idx = kv_head_idx * GQA_F + gqa_idx;

        thread U q[QL][qk_per_thread];
        thread U o[QL][v_per_thread];
        float4 max_score = Limits<U>::finite_min;
        float4 sum_exp = 0.0f;
        float4 max_score2 = Limits<U>::finite_min;
        float4 sum_exp2 = 0.0f;

        for (int j = 0; j < QL; ++j) {
            const device InT* q_ptr = queries
                + (q_head_idx * QL + j) * D + simd_lid * qk_per_thread;
            for (int i = 0; i < qk_per_thread; ++i) {
                q[j][i] = static_cast<U>(scale) * static_cast<U>(q_ptr[i]);
            }
            for (int i = 0; i < v_per_thread; ++i) {
                o[j][i] = 0.0f;
            }
        }

        const device InT* k_ptr = keys
            + (size_t)kv_head_idx * k_head_seq * D
            + (size_t)block_idx * D
            + simd_lid * qk_per_thread;
        const device InT* v_ptr = values
            + (size_t)kv_head_idx * v_head_seq * D
            + (size_t)block_idx * D
            + simd_lid * v_per_thread;

        // Rows visible to every query row run branch-free; the last QL-1
        // rows take the per-row causal predicate in the tail loop below.
        const int n_full = n_kv - QL;

        for (int n = block_idx; n <= n_full; n += blocks) {
            U k_vec[qk_per_thread];
            for (int i = 0; i < qk_per_thread; ++i) {
                k_vec[i] = static_cast<U>(k_ptr[i]);
            }
            float4 score = 0.0f;
            float4 score2 = 0.0f;
            for (int i = 0; i < qk_per_thread; ++i) {
                score.x += q[0][i] * k_vec[i];
                if (QL > 1) score.y += q[1][i] * k_vec[i];
                if (QL > 2) score.z += q[2][i] * k_vec[i];
                if (QL > 3) score.w += q[3][i] * k_vec[i];
                if (QH > 0) score2.x += q[4][i] * k_vec[i];
                if (QH > 1) score2.y += q[5][i] * k_vec[i];
                if (QH > 2) score2.z += q[6][i] * k_vec[i];
                if (QH > 3) score2.w += q[7][i] * k_vec[i];
            }
            score = mtplx_score_sum<StockReduction>(score);
            if (QH > 0) score2 = mtplx_score_sum<StockReduction>(score2);
            float4 new_max = metal::max(max_score, score);
            float4 factor = fast::exp(max_score - new_max);
            float4 exp_score = fast::exp(score - new_max);
            max_score = new_max;
            sum_exp = sum_exp * factor + exp_score;
            float4 factor2 = 1.0f;
            float4 exp_score2 = 0.0f;
            if (QH > 0) {
                float4 new_max2 = metal::max(max_score2, score2);
                factor2 = fast::exp(max_score2 - new_max2);
                exp_score2 = fast::exp(score2 - new_max2);
                max_score2 = new_max2;
                sum_exp2 = sum_exp2 * factor2 + exp_score2;
            }
            for (int i = 0; i < v_per_thread; ++i) {
                const U v = static_cast<U>(v_ptr[i]);
                o[0][i] = o[0][i] * factor.x + exp_score.x * v;
                if (QL > 1) o[1][i] = o[1][i] * factor.y + exp_score.y * v;
                if (QL > 2) o[2][i] = o[2][i] * factor.z + exp_score.z * v;
                if (QL > 3) o[3][i] = o[3][i] * factor.w + exp_score.w * v;
                if (QH > 0) o[4][i] = o[4][i] * factor2.x + exp_score2.x * v;
                if (QH > 1) o[5][i] = o[5][i] * factor2.y + exp_score2.y * v;
                if (QH > 2) o[6][i] = o[6][i] * factor2.z + exp_score2.z * v;
                if (QH > 3) o[7][i] = o[7][i] * factor2.w + exp_score2.w * v;
            }
            k_ptr += (size_t)blocks * D;
            v_ptr += (size_t)blocks * D;
        }

        {
            const int first = n_full + 1;
            int n0 = block_idx;
            if (n0 < first) {
                const int steps = (first - n0 + blocks - 1) / blocks;
                n0 += steps * blocks;
            }
            const device InT* k_tail = keys
                + (size_t)kv_head_idx * k_head_seq * D
                + (size_t)n0 * D + simd_lid * qk_per_thread;
            const device InT* v_tail = values
                + (size_t)kv_head_idx * v_head_seq * D
                + (size_t)n0 * D + simd_lid * v_per_thread;
            for (int n = n0; n < n_kv; n += blocks) {
                U k_vec[qk_per_thread];
                for (int i = 0; i < qk_per_thread; ++i) {
                    k_vec[i] = static_cast<U>(k_tail[i]);
                }
                float4 score = 0.0f;
                float4 score2 = 0.0f;
                for (int i = 0; i < qk_per_thread; ++i) {
                    score.x += q[0][i] * k_vec[i];
                    if (QL > 1) score.y += q[1][i] * k_vec[i];
                    if (QL > 2) score.z += q[2][i] * k_vec[i];
                    if (QL > 3) score.w += q[3][i] * k_vec[i];
                    if (QH > 0) score2.x += q[4][i] * k_vec[i];
                    if (QH > 1) score2.y += q[5][i] * k_vec[i];
                    if (QH > 2) score2.z += q[6][i] * k_vec[i];
                    if (QH > 3) score2.w += q[7][i] * k_vec[i];
                }
                score = mtplx_score_sum<StockReduction>(score);
                if (QH > 0) score2 = mtplx_score_sum<StockReduction>(score2);
                // Query row j attends to n iff n <= n_kv - QL + j.
                float4 vis;
                vis.x = (n <= n_kv - QL + 0) ? 1.0f : 0.0f;
                vis.y = (QL > 1 && n <= n_kv - QL + 1) ? 1.0f : 0.0f;
                vis.z = (QL > 2 && n <= n_kv - QL + 2) ? 1.0f : 0.0f;
                vis.w = (QL > 3 && n <= n_kv - QL + 3) ? 1.0f : 0.0f;
                score = score * vis + (1.0f - vis) * Limits<U>::finite_min;
                float4 new_max = metal::max(max_score, score);
                float4 factor = fast::exp(max_score - new_max);
                float4 exp_score = fast::exp(score - new_max) * vis;
                max_score = new_max;
                sum_exp = sum_exp * factor + exp_score;
                float4 factor2 = 1.0f;
                float4 exp_score2 = 0.0f;
                if (QH > 0) {
                    float4 vis2;
                    vis2.x = (n <= n_kv - QL + 4) ? 1.0f : 0.0f;
                    vis2.y = (QH > 1 && n <= n_kv - QL + 5) ? 1.0f : 0.0f;
                    vis2.z = (QH > 2 && n <= n_kv - QL + 6) ? 1.0f : 0.0f;
                    vis2.w = (QH > 3 && n <= n_kv - QL + 7) ? 1.0f : 0.0f;
                    score2 = score2 * vis2 + (1.0f - vis2) * Limits<U>::finite_min;
                    float4 new_max2 = metal::max(max_score2, score2);
                    factor2 = fast::exp(max_score2 - new_max2);
                    exp_score2 = fast::exp(score2 - new_max2) * vis2;
                    max_score2 = new_max2;
                    sum_exp2 = sum_exp2 * factor2 + exp_score2;
                }
                for (int i = 0; i < v_per_thread; ++i) {
                    const U v = static_cast<U>(v_tail[i]);
                    o[0][i] = o[0][i] * factor.x + exp_score.x * v;
                    if (QL > 1) o[1][i] = o[1][i] * factor.y + exp_score.y * v;
                    if (QL > 2) o[2][i] = o[2][i] * factor.z + exp_score.z * v;
                    if (QL > 3) o[3][i] = o[3][i] * factor.w + exp_score.w * v;
                    if (QH > 0) o[4][i] = o[4][i] * factor2.x + exp_score2.x * v;
                    if (QH > 1) o[5][i] = o[5][i] * factor2.y + exp_score2.y * v;
                    if (QH > 2) o[6][i] = o[6][i] * factor2.z + exp_score2.z * v;
                    if (QH > 3) o[7][i] = o[7][i] * factor2.w + exp_score2.w * v;
                }
                k_tail += (size_t)blocks * D;
                v_tail += (size_t)blocks * D;
            }
        }

        for (int j = 0; j < QL; ++j) {
            const int o_offset = q_head_idx * QL + j;
            device PartT* p = partials
                + ((size_t)o_offset * blocks + block_idx) * V
                + simd_lid * v_per_thread;
            for (int i = 0; i < v_per_thread; ++i) {
                float numerator = o[j][i];
                // Match the stock intermediate rounding when representable.
                // The float storage still preserves large FP16 numerators.
                p[i] = (StockReduction && metal::abs(numerator) <= 65504.0f)
                    ? static_cast<PartT>(static_cast<InT>(numerator))
                    : static_cast<PartT>(numerator);
            }
            if (simd_lid == 0) {
                const float se = (j < 4) ? sum_exp[j] : sum_exp2[j - 4];
                const float ms = (j < 4) ? max_score[j] : max_score2[j - 4];
                sums[o_offset * blocks + block_idx] = se;
                maxs[o_offset * blocks + block_idx] = ms;
            }
        }
    """
    return mx.fast.metal_kernel(
        name="mtplx_sdpa_gqa_packed_partials",
        input_names=[
            "queries",
            "keys",
            "values",
            "offset",
            "k_head_seq",
            "v_head_seq",
            "scale",
            "blocks",
        ],
        output_names=["partials", "sums", "maxs"],
        header="""
            template <bool StockReduction>
            inline float4 mtplx_score_sum(float4 x) {
                if constexpr (StockReduction) {
                    return float4(simd_sum(x.x), simd_sum(x.y), simd_sum(x.z), simd_sum(x.w));
                }
                for (int offset = 16; offset > 0; offset >>= 1)
                    x += simd_shuffle_xor(x, offset);
                return x;
            }
        """,
        source=source,
    )


# Distinct reduction grids begin at 16K and 64K. The first probe exercises a
# populated 256-lane grid; a 512-key fixture never tested its running rescale.
PROOF_CAPACITIES = (8192, 16384, 65536)
TENSOR_UNIT_FLOOR = PROOF_CAPACITIES[0]
PORTABLE_START = 2048


def verify_widths(wide=False):
    return range(2, 17 if wide else 9)


def verify_kernel(rows, wide, *, portable=False):
    if portable and rows <= 8:
        return sdpa_gqa_packed_portable
    return sdpa_gqa_packed_tail_grouped if wide and rows >= 7 else sdpa_gqa_packed_tail


def _portable_vector_blocks(simds, capacity):
    return _env_blocks_override() or _compute_blocks(simds, capacity, stock=True)


def _reduction_plan(kernel, heads, rows, capacity):
    if kernel is sdpa_gqa_packed_portable:
        simds = rows * (heads[0] // heads[1])
        if simds > 32:
            return "packed_value_rows"
        return _portable_vector_blocks(simds, capacity)
    return _blocks_for_capacity(capacity)


def threshold_from_env(default=TENSOR_UNIT_FLOOR):
    raw = os.environ.get("MTPLX_GQA_PACKED_SDPA_THRESHOLD", "")
    try:
        return max(16, int(raw)) if raw else default
    except ValueError:
        return default


def proof_context_budget(path, config, geometry):
    """Price only contexts the loaded model's RAM envelope and served dense layout admit."""
    from mtplx.backends.signature import text_section
    from mtplx.engine_session import model_weights_bytes
    from mtplx.generation import _dense_decode_max_context, _memory_budget_env_bytes, _env_int
    from mtplx.memory_plan import detect_total_ram_bytes, mtp_history_bytes_per_token_from_config, plan_memory
    from mtplx.system_memory import read_system_memory, reading_floors

    maximum = min(int(text_section(config).get("max_position_embeddings") or PROOF_CAPACITIES[-1]),
                  _dense_decode_max_context())
    requested = _env_int("MTPLX_CONTEXT_WINDOW_TOKENS", 0)
    if requested > 0:
        maximum = min(maximum, requested)
    plan = plan_memory(total_ram_bytes=detect_total_ram_bytes(), model_weights_bytes=model_weights_bytes(path),
                       kv_bytes_per_token=geometry.attention_state_bytes_per_token, model_max_context=maximum,
                       mtp_history_bytes_per_token=mtp_history_bytes_per_token_from_config(config),
                       memory_budget_bytes=_memory_budget_env_bytes(),
                       usable_bytes_override=_env_int("MTPLX_MEMORY_LIMIT_BYTES", 0) or None)
    if not plan.available or not plan.model_fits:
        return 0
    limit = min(maximum, plan.context_window_fit)
    reading = read_system_memory()
    if reading is not None:
        shed, _ = reading_floors(reading)
        # Two half KV buffers, the float32 reference for one KV head, and
        # temporary operands: never spend the guard's shed reserve on a proof.
        bytes_per_key = (8 * geometry.kv_heads + 16) * geometry.head_dim
        limit = min(limit, max(0, reading.available_bytes - shed) // bytes_per_key)
    return limit


def model_thresholds(model, path, config, geometry, proofs):
    """Return the per-width floors and admitted context budget. A missing budget disables this model's route."""
    from . import launch_cuts
    from .copy_round_warmup import served_shapes
    from mtplx.attention_split import _env_enabled
    from mtplx.nax_detect import nax_available

    cut = "packed_verify_attention"
    if not launch_cuts.requested(cut):
        return {}, None
    try:
        tensor_units = nax_available()
        if not _env_enabled("MTPLX_GQA_PACKED_SDPA", default=True):
            return {}, None
        budget = proof_context_budget(path, config, geometry)
        shapes = served_shapes(getattr(model, "language_model", model))
        if shapes is None or shapes.attention != (geometry.heads, geometry.kv_heads, geometry.head_dim):
            reason = "loaded attention differs from config"
        elif budget < PORTABLE_START:
            reason = "context memory budget is below the packed verify range"
        elif tensor_units:
            return None, budget
        else:
            floors = portable_thresholds(geometry, proofs, threshold_from_env(PORTABLE_START), budget,
                                         dtype=shapes.dtype, wide=_env_enabled("MTPLX_GQA_PACKED_WIDE"))
            return floors, budget
    except (MemoryError, OSError, RuntimeError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        reason = f"could not qualify attention on this load: {type(exc).__name__}: {exc}"
    launch_cuts.model_verdict(cut, reason)
    return {}, None


def check_attention(kernel, heads, dtype, rows, capacity):
    """Compare with MLX's own rounding against float32 on the same dtype-rounded inputs."""
    from .first_use import Mismatch

    hq, hk, d = heads
    scale = d**-0.5
    offset = capacity - 19
    seeds = mx.random.split(mx.random.key(51 + rows + capacity), 3)
    q = mx.random.normal((1, hq, rows, d), dtype=dtype, key=seeds[0])
    k = mx.random.normal((1, hk, capacity, d), dtype=dtype, key=seeds[1])
    v = mx.random.normal((1, hk, capacity, d), dtype=dtype, key=seeds[2])
    direction = q.reshape(hk, hq // hk, rows, d).astype(mx.float32).mean(axis=(1, 2))
    # Late dominant keys on the same reduction lanes force a running-max rescale.
    for pos, strength in ((3, 3), (3 + _blocks_for_capacity(capacity) * 5, 6),
                          (offset - 4, 8), (offset + 2, 14)):
        k[:, :, pos, :] = (direction * strength).astype(dtype)
    mask = mx.arange(capacity) <= offset - rows + mx.arange(rows)[:, None]
    got = kernel(queries=q, keys=k, values=v, offset=offset, scale=scale)
    if got is None:
        return None, "the packed kernel did not cover the probed layout"
    stock = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
    if got.shape != stock.shape or got.dtype != stock.dtype:
        return None, Mismatch("packed attention returned a different shape or dtype")
    mx.eval(got, stock)
    if kernel is sdpa_gqa_packed_portable and not mx.array_equal(got, stock).item():
        return None, Mismatch(f"portable verify differs from stock at {rows} rows and capacity {capacity}")
    packed_error = stock_error = peak = 0.0
    for head in range(hk):
        group = slice(head * (hq // hk), (head + 1) * (hq // hk))
        ref = mx.fast.scaled_dot_product_attention(q[:, group].astype(mx.float32),
                                                   k[:, head:head+1].astype(mx.float32),
                                                   v[:, head:head+1].astype(mx.float32), scale=scale, mask=mask)
        errors = mx.stack((mx.max(mx.abs(got[:, group].astype(mx.float32) - ref)),
                           mx.max(mx.abs(stock[:, group].astype(mx.float32) - ref)), mx.max(mx.abs(ref)))).tolist()
        if not all(math.isfinite(x) for x in errors):
            return None, Mismatch("nonfinite packed or reference attention")
        packed_error, stock_error, peak = map(max, (packed_error, stock_error, peak), errors)
    precision = 11 if dtype == mx.float16 else 8
    ulp = math.ldexp(1.0, math.frexp(peak)[1] - precision) if peak else 0.0
    limit = 2 * stock_error + ulp
    if packed_error > limit:
        return None, Mismatch(f"packed error {packed_error:g} exceeds MLX bound {limit:g} at {capacity}")
    return {"capacity": capacity, "packed_max_abs": packed_error, "stock_max_abs": stock_error,
            "ulp": ulp, "bound": limit}, None


def prove_attention(proofs, lane, kernel, heads, dtype, rows, max_context):
    """Check each reduction regime the model can reach; the selfcheck and portable race share these records."""
    capacities = [c for c in PROOF_CAPACITIES if c <= max_context]
    if not capacities:
        if max_context < PORTABLE_START:
            return None, "context memory budget is below the packed verify range"
        capacities = [max_context]
    results = []
    for capacity in capacities:
        result, why = _prove_capacity(proofs, lane, kernel, heads, dtype, rows, capacity)
        if why:
            return None, why
        results.append(result)
    return results, None


def _prove_capacity(proofs, lane, kernel, heads, dtype, rows, capacity):
    key = [*heads, str(dtype), rows, capacity, kernel.__name__, _reduction_plan(kernel, heads, rows, capacity)]
    return proofs.decide(lane, key, lambda: check_attention(kernel, heads, dtype, rows, capacity))


def _price_capacity(kernel, heads, dtype, rows, capacity):
    from .first_use import gpu_minima

    hq, hk, d = heads
    q = mx.ones((1, hq, rows, d), dtype)
    k = mx.zeros((1, hk, capacity, d), dtype)
    v = mx.ones((1, hk, capacity, d), dtype)
    offset = mx.array([capacity - rows], mx.int32)
    mask = mx.arange(capacity) <= offset - rows + mx.arange(rows)[:, None]

    def stock(q, k, v, off, mask):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=d**-0.5, mask=mask)

    def packed(q, k, v, off, mask):
        if kernel is sdpa_gqa_packed_portable:
            return kernel(queries=q, keys=k, values=v, offset=off, scale=d**-0.5, mask=mask)
        return kernel(queries=q, keys=k, values=v, offset=off, scale=d**-0.5)

    return gpu_minima(stock, packed, [q, k, v, offset, mask])


def portable_thresholds(geometry, proofs, threshold, max_context, *, dtype, wide=False):
    """Choose a proved crossover independently for every verify width; stop after worsening losses."""
    from . import launch_cuts

    heads = (geometry.heads, geometry.kv_heads, geometry.head_dim)
    thresholds = {}
    cut = "packed_verify_attention"
    for rows in verify_widths(wide):
        kernel = verify_kernel(rows, wide, portable=True)
        lane = "gqa_packed_sdpa_grouped" if kernel is sdpa_gqa_packed_tail_grouped else "gqa_packed_sdpa"
        _, why = prove_attention(proofs, lane, kernel, heads, dtype, rows, max_context)
        if not launch_cuts.model_verdict(cut, why):
            continue
        capacity = threshold
        previous_loss = None
        while capacity <= max_context:
            # A smaller allocation can use a different stock reduction. A
            # mismatch there cannot veto a larger, independently proved grid.
            if kernel is sdpa_gqa_packed_portable:
                _, why = _prove_capacity(proofs, lane, kernel, heads, dtype, rows, capacity)
                if why:
                    launch_cuts.model_verdict(cut, why)
                    if why.startswith("portable verify differs from stock"):
                        capacity *= 2
                        continue
                    break
            shape = [*heads, rows, str(dtype), lane, capacity, _reduction_plan(kernel, heads, rows, capacity)]
            _, why = proofs.decide(cut, shape, lambda: (True, None),
                                   race=lambda _: _price_capacity(kernel, heads, dtype, rows, capacity))
            if launch_cuts.model_verdict(cut, f"{rows} rows at {capacity}: {why}" if why else None):
                thresholds[rows] = capacity
                break
            receipt = proofs.timing_for(cut, shape)
            if receipt is None:
                break
            ratio = receipt["candidate_gpu_ns"] / receipt["stock_gpu_ns"]
            loss = ratio if receipt["decision"] == "loss" else None
            if loss is not None and previous_loss is not None and loss >= previous_loss:
                break
            previous_loss = loss
            capacity *= 2
    return thresholds


def sdpa_gqa_packed_portable(*, queries, keys, values, offset, scale, mask=None):
    """Group the verify rows using the arithmetic chosen for this geometry by the target."""
    return sdpa_gqa_packed_tail(queries=queries, keys=keys, values=values, offset=offset,
                                scale=scale, stock_reduction=True, mask=mask)


def sdpa_gqa_packed_tail(
    *,
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    offset: int | mx.array,
    scale: float,
    max_q_len: int = 8,
    stock_reduction: bool = False,
    mask: mx.array | None = None,
) -> mx.array | None:
    """Tail-causal SDPA over the first ``offset`` rows of full KV buffers.

    Returns ``None`` when the shape/dtype contract is not met so callers can
    fall back to the stock fused path.
    """

    if not mx.metal.is_available():
        return _bail("metal_unavailable")
    if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        return _bail("ndim")
    bsz, hq, q_len, d = (int(x) for x in queries.shape)
    if bsz != 1:
        return _bail("batch_size")
    if q_len < 2 or q_len > min(8, int(max_q_len)):
        return _bail("q_len")
    hk = int(keys.shape[1])
    capacity = int(keys.shape[2])
    if int(values.shape[1]) != hk or int(values.shape[2]) != capacity:
        return _bail("kv_layout_mismatch")
    kd = int(keys.shape[3])
    vdim = int(values.shape[3])
    if kd != d or vdim != d:
        return _bail("head_dim_mismatch")
    if d not in (64, 96, 128, 256):
        return _bail("head_dim_unsupported")
    if hk <= 0 or hq % hk:
        return _bail("gqa_heads")
    tg_cap = device_threadgroup_cap()
    max_partials_tg = 1024 if tg_cap >= 1024 else M1_MAX_THREADS
    reduce_tg = 1024 if tg_cap >= 1024 else 512
    gqa_factor = hq // hk
    if 32 * gqa_factor > max_partials_tg:
        return _bail("threadgroup_width")
    if queries.dtype not in (mx.bfloat16, mx.float16):
        return _bail("query_dtype")
    if keys.dtype != queries.dtype or values.dtype != queries.dtype:
        return _bail("kv_dtype_mismatch")
    # NOTE: callers must pass the whole allocated buffers (contiguous by
    # construction), never `[..., :offset, :]` views. MLX python exposes no
    # contiguity flag to assert on; a sliced view would still be CORRECT
    # (metal_kernel's ensure_row_contiguous copies it) but would silently
    # reintroduce the whole-buffer copy this kernel exists to avoid.

    if isinstance(offset, mx.array):
        if offset.size != 1:
            return _bail("offset_shape")
        offset_arr = offset.astype(mx.int32).reshape(1)
    else:
        offset_int = int(offset)
        if offset_int <= 0 or offset_int > capacity:
            return _bail("offset_range")
        offset_arr = mx.array([offset_int], dtype=mx.int32)

    if stock_reduction and gqa_factor * q_len > 32:
        # The target uses a matrix product here. Keep its query and score
        # shapes, including the rounding at softmax, then pack the value read.
        query = (queries * scale).reshape(bsz, hk, gqa_factor, q_len, d)
        scores = (query @ keys[:, :, None].swapaxes(-1, -2)).reshape(bsz, hq, q_len, capacity)
        if mask is None:
            mask = mx.arange(capacity) <= offset_arr - q_len + mx.arange(q_len)[:, None]
        probs = mx.softmax(mx.where(mask, scores, mx.finfo(queries.dtype).min), axis=-1, precise=True)
        return (probs.reshape(bsz, hk, gqa_factor * q_len, capacity) @ values).reshape(bsz, hq, q_len, vdim)

    blocks = (_portable_vector_blocks(gqa_factor * q_len, capacity)
              if stock_reduction else _blocks_for_capacity(capacity))
    if blocks <= 0 or blocks % 32:
        return _bail("blocks_geometry")

    kernel = _packed_partials_kernel()
    reduce_kernel = _paged_reduce_kernel()
    if kernel is None or reduce_kernel is None:
        return _bail("kernel_unavailable")

    partial_shape = (bsz, hq, q_len, blocks, vdim)
    stats_shape = (bsz, hq, q_len, blocks)
    partial_dtype = unnormalized_partials_dtype(queries.dtype)
    partials, sums, maxs = kernel(
        inputs=[
            queries,
            keys,
            values,
            offset_arr,
            capacity,
            capacity,
            float(scale),
            int(blocks),
        ],
        template=[
            ("InT", queries.dtype),
            ("PartT", partial_dtype),
            ("StockReduction", stock_reduction),
            ("D", d),
            ("V", vdim),
            ("GQA_F", gqa_factor),
            ("QL", q_len),
        ],
        grid=(hk * 32, gqa_factor, blocks),
        threadgroup=(32, gqa_factor, 1),
        output_shapes=[partial_shape, stats_shape, stats_shape],
        output_dtypes=[partial_dtype, mx.float32, mx.float32],
    )

    (out,) = reduce_kernel(
        inputs=[partials, sums, maxs, int(blocks)],
        template=[
            ("InT", queries.dtype),
            ("V", vdim),
        ],
        grid=(bsz * hq * reduce_tg, q_len, 1),
        threadgroup=(reduce_tg, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )
    return out


@lru_cache(maxsize=None)
def _grouped_partials_kernel():
    """Query-group variant: each workgroup owns <=4 rows of a wide QL window.

    The 2026-08-25 QL sweep measured the second float4 bank as the depth
    cliff (QL4->5 = 2.3x, QL8 = 4-8x vs QL4 at 40-71k): activating bank 2
    doubles per-thread register state and collapses occupancy. This variant
    keeps the PROVEN one-bank topology and widens by threadgroup grid
    instead: grid.y = GQA_F * QGROUPS, each workgroup handling query rows
    [qgroup*4, qgroup*4 + nq). KV rows are re-streamed per group (K1/K3:
    redundant GQA loads are cache-served; register fan-out is what kills).
    """
    if not mx.metal.is_available():
        return None

    source = """
        constexpr int BD = 32;
        constexpr int qk_per_thread = D / BD;
        constexpr int v_per_thread = V / BD;

        typedef float U;

        const int kv_head_idx = threadgroup_position_in_grid.x;
        const int qgroup = threadgroup_position_in_grid.y;
        const int block_idx = threadgroup_position_in_grid.z;
        const int gqa_idx = thread_position_in_threadgroup.y;
        const int simd_lid = thread_index_in_simdgroup;
        const int n_kv = static_cast<int>(offset[0]);

        const int q_head_idx = kv_head_idx * GQA_F + gqa_idx;
        const int q0 = qgroup * 4;
        // NQ_LAST/QGROUPS are template constants: full groups fold nq to a
        // literal 4 and the tail group folds to NQ_LAST, so the dead-lane
        // predicates compile out exactly like the single-bank kernel's QL.
        // NQ_LAST may exceed 4 (mixed grouping, 2026-08-25 v3): the tail
        // group then carries QH2 = NQ_LAST - 4 rows in a small second bank.
        // QH2 <= 2 keeps register state far from the QL8 spill cliff.
        const bool is_tail = qgroup == QGROUPS - 1;
        const int nq = is_tail ? metal::min(NQ_LAST, 4) : 4;
        constexpr int QH2 = (NQ_LAST > 4) ? (NQ_LAST - 4) : 0;
        const int nq2 = is_tail ? QH2 : 0;

        thread U q[4][qk_per_thread];
        thread U o[4][v_per_thread];
        float4 max_score = Limits<U>::finite_min;
        float4 sum_exp = 0.0f;
        thread U q2[QH2 > 0 ? QH2 : 1][qk_per_thread];
        thread U o2[QH2 > 0 ? QH2 : 1][v_per_thread];
        float2 max_score2 = Limits<U>::finite_min;
        float2 sum_exp2 = 0.0f;

        for (int j = 0; j < 4; ++j) {
            const bool live = j < nq;
            const device InT* q_ptr = queries
                + ((size_t)q_head_idx * QL + q0 + (live ? j : 0)) * D
                + simd_lid * qk_per_thread;
            for (int i = 0; i < qk_per_thread; ++i) {
                q[j][i] = live ? static_cast<U>(scale) * static_cast<U>(q_ptr[i]) : U(0);
            }
            for (int i = 0; i < v_per_thread; ++i) {
                o[j][i] = 0.0f;
            }
        }
        if (QH2 > 0) {
            for (int j = 0; j < QH2; ++j) {
                const bool live = j < nq2;
                const device InT* q_ptr = queries
                    + ((size_t)q_head_idx * QL + q0 + 4 + (live ? j : 0)) * D
                    + simd_lid * qk_per_thread;
                for (int i = 0; i < qk_per_thread; ++i) {
                    q2[j][i] = live ? static_cast<U>(scale) * static_cast<U>(q_ptr[i]) : U(0);
                }
                for (int i = 0; i < v_per_thread; ++i) {
                    o2[j][i] = 0.0f;
                }
            }
        }

        const device InT* k_ptr = keys
            + (size_t)kv_head_idx * k_head_seq * D
            + (size_t)block_idx * D
            + simd_lid * qk_per_thread;
        const device InT* v_ptr = values
            + (size_t)kv_head_idx * v_head_seq * D
            + (size_t)block_idx * D
            + simd_lid * v_per_thread;

        // Rows visible to every live row of this group run branch-free;
        // the per-row causal predicate only matters in the last QL rows.
        const int n_full = n_kv - QL + q0;

        for (int n = block_idx; n <= n_full; n += blocks) {
            U k_vec[qk_per_thread];
            for (int i = 0; i < qk_per_thread; ++i) {
                k_vec[i] = static_cast<U>(k_ptr[i]);
            }
            float4 score = 0.0f;
            float2 score2 = 0.0f;
            for (int i = 0; i < qk_per_thread; ++i) {
                score.x += q[0][i] * k_vec[i];
                score.y += q[1][i] * k_vec[i];
                score.z += q[2][i] * k_vec[i];
                score.w += q[3][i] * k_vec[i];
                if (QH2 > 0) score2.x += q2[0][i] * k_vec[i];
                if (QH2 > 1) score2.y += q2[QH2 > 1 ? 1 : 0][i] * k_vec[i];
            }
            for (int off = 16; off > 0; off >>= 1) {
                score += simd_shuffle_xor(score, off);
                if (QH2 > 0) score2 += simd_shuffle_xor(score2, off);
            }
            float4 vis;
            vis.x = (0 < nq) ? 1.0f : 0.0f;
            vis.y = (1 < nq) ? 1.0f : 0.0f;
            vis.z = (2 < nq) ? 1.0f : 0.0f;
            vis.w = (3 < nq) ? 1.0f : 0.0f;
            score = score * vis + (1.0f - vis) * Limits<U>::finite_min;
            float4 new_max = metal::max(max_score, score);
            float4 factor = fast::exp(max_score - new_max);
            float4 exp_score = fast::exp(score - new_max) * vis;
            max_score = new_max;
            sum_exp = sum_exp * factor + exp_score;
            float2 factor2 = 1.0f;
            float2 exp_score2 = 0.0f;
            if (QH2 > 0) {
                float2 vis2;
                vis2.x = (0 < nq2) ? 1.0f : 0.0f;
                vis2.y = (1 < nq2) ? 1.0f : 0.0f;
                score2 = score2 * vis2 + (1.0f - vis2) * Limits<U>::finite_min;
                float2 new_max2 = metal::max(max_score2, score2);
                factor2 = fast::exp(max_score2 - new_max2);
                exp_score2 = fast::exp(score2 - new_max2) * vis2;
                max_score2 = new_max2;
                sum_exp2 = sum_exp2 * factor2 + exp_score2;
            }
            for (int i = 0; i < v_per_thread; ++i) {
                const U v = static_cast<U>(v_ptr[i]);
                o[0][i] = o[0][i] * factor.x + exp_score.x * v;
                o[1][i] = o[1][i] * factor.y + exp_score.y * v;
                o[2][i] = o[2][i] * factor.z + exp_score.z * v;
                o[3][i] = o[3][i] * factor.w + exp_score.w * v;
                if (QH2 > 0) o2[0][i] = o2[0][i] * factor2.x + exp_score2.x * v;
                if (QH2 > 1) o2[QH2 > 1 ? 1 : 0][i]
                    = o2[QH2 > 1 ? 1 : 0][i] * factor2.y + exp_score2.y * v;
            }
            k_ptr += (size_t)blocks * D;
            v_ptr += (size_t)blocks * D;
        }

        {
            const int first = n_full + 1;
            int n0 = block_idx;
            if (n0 < first) {
                const int steps = (first - n0 + blocks - 1) / blocks;
                n0 += steps * blocks;
            }
            const device InT* k_tail = keys
                + (size_t)kv_head_idx * k_head_seq * D
                + (size_t)n0 * D + simd_lid * qk_per_thread;
            const device InT* v_tail = values
                + (size_t)kv_head_idx * v_head_seq * D
                + (size_t)n0 * D + simd_lid * v_per_thread;
            for (int n = n0; n < n_kv; n += blocks) {
                U k_vec[qk_per_thread];
                for (int i = 0; i < qk_per_thread; ++i) {
                    k_vec[i] = static_cast<U>(k_tail[i]);
                }
                float4 score = 0.0f;
                float2 score2 = 0.0f;
                for (int i = 0; i < qk_per_thread; ++i) {
                    score.x += q[0][i] * k_vec[i];
                    score.y += q[1][i] * k_vec[i];
                    score.z += q[2][i] * k_vec[i];
                    score.w += q[3][i] * k_vec[i];
                    if (QH2 > 0) score2.x += q2[0][i] * k_vec[i];
                    if (QH2 > 1) score2.y += q2[QH2 > 1 ? 1 : 0][i] * k_vec[i];
                }
                for (int off = 16; off > 0; off >>= 1) {
                    score += simd_shuffle_xor(score, off);
                    if (QH2 > 0) score2 += simd_shuffle_xor(score2, off);
                }
                // Row j of this group is global row q0+j: visible iff
                // n <= n_kv - QL + q0 + j (and the row exists).
                float4 vis;
                vis.x = (0 < nq && n <= n_full + 0) ? 1.0f : 0.0f;
                vis.y = (1 < nq && n <= n_full + 1) ? 1.0f : 0.0f;
                vis.z = (2 < nq && n <= n_full + 2) ? 1.0f : 0.0f;
                vis.w = (3 < nq && n <= n_full + 3) ? 1.0f : 0.0f;
                score = score * vis + (1.0f - vis) * Limits<U>::finite_min;
                float4 new_max = metal::max(max_score, score);
                float4 factor = fast::exp(max_score - new_max);
                float4 exp_score = fast::exp(score - new_max) * vis;
                max_score = new_max;
                sum_exp = sum_exp * factor + exp_score;
                float2 factor2 = 1.0f;
                float2 exp_score2 = 0.0f;
                if (QH2 > 0) {
                    // Bank-2 row j is global row q0+4+j.
                    float2 vis2;
                    vis2.x = (0 < nq2 && n <= n_full + 4) ? 1.0f : 0.0f;
                    vis2.y = (1 < nq2 && n <= n_full + 5) ? 1.0f : 0.0f;
                    score2 = score2 * vis2 + (1.0f - vis2) * Limits<U>::finite_min;
                    float2 new_max2 = metal::max(max_score2, score2);
                    factor2 = fast::exp(max_score2 - new_max2);
                    exp_score2 = fast::exp(score2 - new_max2) * vis2;
                    max_score2 = new_max2;
                    sum_exp2 = sum_exp2 * factor2 + exp_score2;
                }
                for (int i = 0; i < v_per_thread; ++i) {
                    const U v = static_cast<U>(v_tail[i]);
                    o[0][i] = o[0][i] * factor.x + exp_score.x * v;
                    o[1][i] = o[1][i] * factor.y + exp_score.y * v;
                    o[2][i] = o[2][i] * factor.z + exp_score.z * v;
                    o[3][i] = o[3][i] * factor.w + exp_score.w * v;
                    if (QH2 > 0) o2[0][i] = o2[0][i] * factor2.x + exp_score2.x * v;
                    if (QH2 > 1) o2[QH2 > 1 ? 1 : 0][i]
                        = o2[QH2 > 1 ? 1 : 0][i] * factor2.y + exp_score2.y * v;
                }
                k_tail += (size_t)blocks * D;
                v_tail += (size_t)blocks * D;
            }
        }

        for (int j = 0; j < nq; ++j) {
            const int o_offset = q_head_idx * QL + q0 + j;
            device PartT* p = partials
                + ((size_t)o_offset * blocks + block_idx) * V
                + simd_lid * v_per_thread;
            for (int i = 0; i < v_per_thread; ++i) {
                p[i] = static_cast<PartT>(o[j][i]);
            }
            if (simd_lid == 0) {
                sums[o_offset * blocks + block_idx] = sum_exp[j];
                maxs[o_offset * blocks + block_idx] = max_score[j];
            }
        }
        for (int j = 0; j < nq2; ++j) {
            const int o_offset = q_head_idx * QL + q0 + 4 + j;
            device PartT* p = partials
                + ((size_t)o_offset * blocks + block_idx) * V
                + simd_lid * v_per_thread;
            for (int i = 0; i < v_per_thread; ++i) {
                p[i] = static_cast<PartT>(o2[j][i]);
            }
            if (simd_lid == 0) {
                sums[o_offset * blocks + block_idx] = sum_exp2[j];
                maxs[o_offset * blocks + block_idx] = max_score2[j];
            }
        }
    """
    return mx.fast.metal_kernel(
        name="mtplx_sdpa_gqa_packed_grouped_partials",
        input_names=[
            "queries",
            "keys",
            "values",
            "offset",
            "k_head_seq",
            "v_head_seq",
            "scale",
            "blocks",
        ],
        output_names=["partials", "sums", "maxs"],
        source=source,
    )


def sdpa_gqa_packed_tail_grouped(
    *,
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    offset: int | mx.array,
    scale: float,
    max_q_len: int = 16,
) -> mx.array | None:
    """Wide-QL tail-causal SDPA: query groups of <=4 rows per workgroup.

    Same contract as :func:`sdpa_gqa_packed_tail` but for ``2 <= q_len <= 16``.
    Returns ``None`` on any contract miss (callers fall back to stock).
    """

    if not mx.metal.is_available():
        return _bail("metal_unavailable")
    if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        return _bail("ndim")
    bsz, hq, q_len, d = (int(x) for x in queries.shape)
    if bsz != 1:
        return _bail("batch_size")
    if q_len < 2 or q_len > min(16, int(max_q_len)):
        return _bail("q_len")
    hk = int(keys.shape[1])
    capacity = int(keys.shape[2])
    vdim = int(values.shape[3])
    if int(values.shape[1]) != hk or int(values.shape[2]) != capacity:
        return _bail("kv_shape_mismatch")
    if int(keys.shape[3]) != d:
        return _bail("head_dim_mismatch")
    if d not in (64, 96, 128, 256):
        return _bail("head_dim_unsupported")
    if hk <= 0 or hq % hk:
        return _bail("gqa_heads")
    tg_cap = device_threadgroup_cap()
    max_partials_tg = 1024 if tg_cap >= 1024 else M1_MAX_THREADS
    reduce_tg = 1024 if tg_cap >= 1024 else 512
    gqa_factor = hq // hk
    if 32 * gqa_factor > max_partials_tg:
        return _bail("threadgroup_width")
    if queries.dtype not in (mx.bfloat16, mx.float16):
        return _bail("query_dtype")
    if keys.dtype != queries.dtype or values.dtype != queries.dtype:
        return _bail("kv_dtype_mismatch")

    if isinstance(offset, mx.array):
        if offset.size != 1:
            return _bail("offset_shape")
        offset_arr = offset.astype(mx.int32).reshape(1)
    else:
        offset_int = int(offset)
        if offset_int <= 0 or offset_int > capacity:
            return _bail("offset_range")
        offset_arr = mx.array([offset_int], dtype=mx.int32)

    # Mixed grouping (v3, 2026-08-25): at QL9/10 a 5-6 row tail group saves
    # a whole extra KV walk (4+5 / 4+6 vs 4+4+1 / 4+4+2). The sweep priced
    # per-walk costs 4-row 1.65ms/layer-16th, 5-row 2.62, 6-row 3.03 at 71k
    # -- two mixed walks beat three narrow ones only at QL9-10.
    if q_len in (9, 10):
        qgroups = 2
    else:
        qgroups = (q_len + 3) // 4
    base_blocks = _blocks_for_capacity(capacity)
    blocks = max(256, base_blocks // qgroups)
    blocks -= blocks % 32
    if blocks <= 0 or blocks % 32:
        return _bail("blocks_geometry")

    kernel = _grouped_partials_kernel()
    reduce_kernel = _paged_reduce_kernel()
    if kernel is None or reduce_kernel is None:
        return _bail("kernel_unavailable")

    partial_shape = (bsz, hq, q_len, blocks, vdim)
    stats_shape = (bsz, hq, q_len, blocks)
    partial_dtype = unnormalized_partials_dtype(queries.dtype)
    partials, sums, maxs = kernel(
        inputs=[
            queries,
            keys,
            values,
            offset_arr,
            capacity,
            capacity,
            float(scale),
            int(blocks),
        ],
        template=[
            ("InT", queries.dtype),
            ("PartT", partial_dtype),
            ("D", d),
            ("V", vdim),
            ("GQA_F", gqa_factor),
            ("QL", q_len),
            ("QGROUPS", qgroups),
            ("NQ_LAST", q_len - 4 * (qgroups - 1)),
        ],
        grid=(hk * 32, gqa_factor * qgroups, blocks),
        threadgroup=(32, gqa_factor, 1),
        output_shapes=[partial_shape, stats_shape, stats_shape],
        output_dtypes=[partial_dtype, mx.float32, mx.float32],
    )

    (out,) = reduce_kernel(
        inputs=[partials, sums, maxs, int(blocks)],
        template=[
            ("InT", queries.dtype),
            ("V", vdim),
        ],
        grid=(bsz * hq * reduce_tg, q_len, 1),
        threadgroup=(reduce_tg, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )
    return out
