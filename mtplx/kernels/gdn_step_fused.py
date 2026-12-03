"""One-dispatch GDN decode step: conv+silu+l2norm + g/beta + delta + gated norm.

The 2026-08-27 dispatch ladder's slice 3. At qL=1 the GDN layer today runs
in_proj GEMV -> mtplx_gdn_conv_norm -> (sigmoid/compute_g elementwise) ->
gated_delta_step -> SigmoidRMSNormGated elementwise -> out_proj GEMV: four
kernel/elementwise dispatches BETWEEN the two library GEMVs, all on one
dependent chain. This kernel replaces those four with ONE dispatch, keeping
both GEMVs as library calls per the kernel-shape law (receipts: in_proj +3%,
gate_up +2.7% merges won; hand-rolled GEMV replacements lost 3-for-3).

Geometry (family): conv_dim 10240 = q 16x128 | k 16x128 | v 48x128,
Hk=16, Hv=48, Dk=Dv=128, conv kernel 4, sigmoid output gate, fp32 state.

One threadgroup per value head (48 TGs x 256 threads):
  phase 1  conv over the head's 384 channels (its q/k head shared by 3 TGs,
           recomputed — 4-tap dot, trivial; conv-state roll written by the
           hv%3==0 owner for q/k, uniquely for v) + silu
  phase 1b per-head l2norm on q/k (q pre-scaled by Dk^-0.5), g/beta from
           A_log/dt_bias/a/b (each thread redundantly, register-cheap)
  phase 2  delta recurrence: 8 simdgroups x 16 rows; per row the 32 lanes
           hold state[dv, :] (4 floats each), mirroring mlx_lm's
           gated_delta_step exactly (decay -> kv_mem -> delta -> update ->
           out), state written back fp32
  phase 3  SigmoidRMSNormGated epilogue with the module's exact rounding:
           out rounded to T (the stock kernel emits InT), rms_norm in fp32,
           normed rounded to T, then sigmoid(z)*x in fp32, rounded to T

Verify rows (S>1) and ragged/masked shapes never reach this kernel — the
module gate mirrors mtplx_gdn_conv_norm's, so capture-commit's stash path
(which needs the stock chain's materialized rows) is untouched.
"""

from functools import lru_cache

import mlx.core as mx

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_SRC = """
    constexpr int ELEMS_PER_LANE = HD / 32;
    const float inv_scale = metal::rsqrt(float(HD));

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / uint(HV_PER_HK);

    threadgroup float qn[HD];
    threadgroup float kn[HD];
    threadgroup float vraw[HD];
    threadgroup float outv[HD];
    threadgroup float part[8];

    // ---- phase 1: conv + silu over this head's 3*HD channels ----
    for (uint i = tid; i < uint(3 * HD); i += 256u) {
      uint g;
      if (i < uint(HD)) {
        g = hk * uint(HD) + i;                         // q section
      } else if (i < uint(2 * HD)) {
        g = uint(QK) + hk * uint(HD) + (i - uint(HD)); // k section
      } else {
        g = uint(2 * QK) + hv * uint(HD) + (i - uint(2 * HD)); // v section
      }
      float acc = 0.0f;
      for (int t = 0; t < KSIZE - 1; ++t) {
        acc += (float)cw[g * uint(KSIZE) + uint(t)] * (float)state[uint(t) * uint(C) + g];
      }
      acc += (float)cw[g * uint(KSIZE) + uint(KSIZE - 1)] * (float)xnew[g];
      const float sv = acc / (1.0f + metal::exp(-acc));

      // rolled conv state: v channels owned uniquely; q/k written by the
      // hv%HV_PER_HK==0 sibling so each channel has exactly one writer.
      if (i >= uint(2 * HD) || (hv % uint(HV_PER_HK)) == 0u) {
        for (int t = 0; t < KSIZE - 2; ++t) {
          state_out[uint(t) * uint(C) + g] = state[uint(t + 1) * uint(C) + g];
        }
        state_out[uint(KSIZE - 2) * uint(C) + g] = xnew[g];
      }

      if (i < uint(HD)) {
        qn[i] = sv;
      } else if (i < uint(2 * HD)) {
        kn[i - uint(HD)] = sv;
      } else {
        // stock path rounds v to T at the conv-kernel boundary
        vraw[i - uint(2 * HD)] = (float)(T)sv;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- phase 1b: per-head l2norm (fp32, eps on sum of squares) ----
    {
      float pq = 0.0f;
      float pk = 0.0f;
      for (uint i = tid; i < uint(HD); i += 256u) {
        pq += qn[i] * qn[i];
        pk += kn[i] * kn[i];
      }
      pq = simd_sum(pq);
      if (lane == 0) part[sg] = pq;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float qsum = part[0] + part[1] + part[2] + part[3]
                       + part[4] + part[5] + part[6] + part[7];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      pk = simd_sum(pk);
      if (lane == 0) part[sg] = pk;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float ksum = part[0] + part[1] + part[2] + part[3]
                       + part[4] + part[5] + part[6] + part[7];
      const float qinv = metal::rsqrt(qsum + 1e-6f) * inv_scale;
      const float kinv = metal::rsqrt(ksum + 1e-6f);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < uint(HD); i += 256u) {
        qn[i] = (float)(T)(qn[i] * qinv);
        kn[i] = (float)(T)(kn[i] * kinv);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- g / beta (redundant per thread; matches compute_g + sigmoid) ----
    const float a_v = (float)a_row[hv] + (float)dt_bias[hv];
    // softplus = logaddexp(x, 0) = max(x,0) + log1p(exp(-|x|))
    const float sp = metal::max(a_v, 0.0f)
                   + metal::log(1.0f + metal::exp(-metal::abs(a_v)));
    const float g_dec = metal::exp(-metal::exp((float)A_log[hv]) * sp);
    const float b_v = (float)b_row[hv];
    const float beta = 1.0f / (1.0f + metal::exp(-b_v));

    // ---- phase 2: delta recurrence, one simdgroup per row, stride 8 ----
    for (uint dv = sg; dv < uint(HD); dv += 8u) {
      const uint srow = (hv * uint(HD) + dv) * uint(HD);
      float s[ELEMS_PER_LANE];
      float kv_mem = 0.0f;
      for (int e = 0; e < ELEMS_PER_LANE; ++e) {
        const uint kidx = uint(ELEMS_PER_LANE) * lane + uint(e);
        s[e] = (float)dstate[srow + kidx] * g_dec;
        kv_mem += s[e] * kn[kidx];
      }
      kv_mem = simd_sum(kv_mem);
      const float delta = (vraw[dv] - kv_mem) * beta;
      float out = 0.0f;
      for (int e = 0; e < ELEMS_PER_LANE; ++e) {
        const uint kidx = uint(ELEMS_PER_LANE) * lane + uint(e);
        s[e] += kn[kidx] * delta;
        out += s[e] * qn[kidx];
        dstate_out[srow + kidx] = (StT)s[e];
      }
      out = simd_sum(out);
      if (lane == 0) {
        // the stock kernel emits InT here; keep that rounding
        outv[dv] = (float)(T)out;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- phase 3: SigmoidRMSNormGated / SiLURMSNormGated epilogue ----
    {
      float e = 0.0f;
      for (uint i = tid; i < uint(HD); i += 256u) {
        e += outv[i] * outv[i];
      }
      e = simd_sum(e);
      if (lane == 0) part[sg] = e;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float total_e = part[0] + part[1] + part[2] + part[3]
                          + part[4] + part[5] + part[6] + part[7];
      const float mean = total_e / float(HD);
      const float rinv = metal::rsqrt(mean + 1e-6f);
      for (uint i = tid; i < uint(HD); i += 256u) {
        const float normed = (float)(T)(outv[i] * rinv * (float)norm_w[i]);
        const float zf = (float)z_row[hv * uint(HD) + i];
        const float gate = GATE_SILU
            ? (zf / (1.0f + metal::exp(-zf)))
            : (1.0f / (1.0f + metal::exp(-zf)));
        y[hv * uint(HD) + i] = (T)(gate * normed);
      }
    }
"""


def gdn_step_supported(
    conv_dim: int,
    key_dim: int,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
    kernel_size: int = 4,
    *,
    output_gate_type: str = "sigmoid",
) -> bool:
    """Hardware capability gate for the one-dispatch GDN decode step."""

    c = int(conv_dim)
    qk = int(key_dim)
    hk = int(num_k_heads)
    hv = int(num_v_heads)
    hd = int(head_dim)
    ks = int(kernel_size)
    if output_gate_type not in ("sigmoid", "silu"):
        return False
    if c <= 0 or qk <= 0 or hk <= 0 or hv <= 0 or ks < 2 or ks > 16:
        return False
    if hv % hk != 0 or qk != hk * hd or c != 2 * qk + hv * hd:
        return False
    # Per-head TG buffers: 4 * HD floats + 8 floats <= 32 KiB; lane tile HD/32 <= 8.
    return hd > 0 and hd % 32 == 0 and hd <= 256 and (4 * hd + 8) * 4 <= 32768


@lru_cache(maxsize=None)
def _kernel(t_dtype: mx.Dtype, s_dtype: mx.Dtype):
    t_tag = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(t_dtype, "unk")
    s_tag = {mx.float32: "f32", mx.bfloat16: "bf16"}.get(s_dtype, "unk")
    return mx.fast.metal_kernel(
        name=f"mtplx_gdn_step_fused_{t_tag}_{s_tag}",
        input_names=[
            "xnew",
            "z_row",
            "a_row",
            "b_row",
            "state",
            "cw",
            "A_log",
            "dt_bias",
            "dstate",
            "norm_w",
        ],
        output_names=["y", "state_out", "dstate_out"],
        header=_HEADER,
        source=_SRC,
    )


def fused_gdn_step(
    qkv_row: mx.array,
    z_row: mx.array,
    a_row: mx.array,
    b_row: mx.array,
    conv_state: mx.array,
    conv_w: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    delta_state: mx.array,
    norm_w: mx.array,
    *,
    num_k_heads: int | None = None,
    output_gate_type: str = "sigmoid",
):
    """One-dispatch GDN decode step supporting both sigmoid and silu output gates."""

    conv_dim = int(qkv_row.shape[-1])
    ksize = int(conv_state.shape[0]) + 1
    num_v_heads = int(a_row.shape[-1])
    head_dim = int(norm_w.shape[-1])
    val_dim = num_v_heads * head_dim
    key_dim = (conv_dim - val_dim) // 2
    hk = int(num_k_heads) if num_k_heads is not None else key_dim // head_dim
    if not gdn_step_supported(
        conv_dim,
        key_dim,
        hk,
        num_v_heads,
        head_dim,
        ksize,
        output_gate_type=output_gate_type,
    ):
        raise ValueError(
            f"unsupported gdn_step_fused geometry: C={conv_dim}, QK={key_dim}, "
            f"Hk={hk}, Hv={num_v_heads}, HD={head_dim}, K={ksize}, gate={output_gate_type!r}"
        )
    hv_per_hk = num_v_heads // hk
    cw = conv_w.reshape(conv_dim, ksize)
    kern = _kernel(qkv_row.dtype, delta_state.dtype)
    y, ns, nds = kern(
        inputs=[
            qkv_row,
            z_row,
            a_row,
            b_row,
            conv_state.reshape(-1),
            cw.reshape(-1),
            A_log,
            dt_bias,
            delta_state.reshape(-1),
            norm_w,
        ],
        template=[
            ("T", qkv_row.dtype),
            ("StT", delta_state.dtype),
            ("C", conv_dim),
            ("QK", key_dim),
            ("HD", head_dim),
            ("HV_PER_HK", hv_per_hk),
            ("KSIZE", ksize),
            ("GATE_SILU", 1 if output_gate_type == "silu" else 0),
        ],
        grid=(256, 1, num_v_heads),
        threadgroup=(256, 1, 1),
        output_shapes=[(val_dim,), (ksize - 1, conv_dim), (num_v_heads, head_dim, head_dim)],
        output_dtypes=[qkv_row.dtype, qkv_row.dtype, delta_state.dtype],
    )
    return y, ns, nds
